# Copyright (c) 2025, Biao Zhang.

import math
import sys
from typing import Iterable

import torch
import torch.nn.functional as F

import utils.misc as misc
import utils.lr_sched as lr_sched


# ── Loss helpers ───────────────────────────────────────────────────────────────

def points_gradient(inputs, outputs):
    d_points = torch.ones_like(outputs, requires_grad=False, device=outputs.device)
    points_grad = torch.autograd.grad(
        outputs=outputs,
        inputs=inputs,
        grad_outputs=d_points,
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]
    return points_grad


def chamfer_loss(pred: torch.Tensor, gt: torch.Tensor, n_subsample: int = 2048) -> torch.Tensor:
    """Bidirectional Chamfer distance (L2), with optional subsampling for memory."""
    if pred.shape[1] > n_subsample:
        idx = torch.randperm(pred.shape[1], device=pred.device)[:n_subsample]
        pred = pred[:, idx]
    if gt.shape[1] > n_subsample:
        idx = torch.randperm(gt.shape[1], device=gt.device)[:n_subsample]
        gt = gt[:, idx]
    dist = torch.cdist(pred.float(), gt.float())   # [B, n, m]
    return dist.min(dim=2)[0].mean() + dist.min(dim=1)[0].mean()


def surfel_loss(pred_xyz: torch.Tensor, pred_normals: torch.Tensor,
                gt_xyz: torch.Tensor,   gt_normals: torch.Tensor,
                n_subsample: int = 2048):
    """Bidirectional Chamfer (positions) + normal alignment at matched pairs.

    Normal alignment: 1 - cos(n_pred, n_gt) at nearest-neighbour pairs,
    bidirectional. Uses signed cosine so the decoder learns consistent
    outward-facing normals (required for cross-decoder consistency loss).

    Returns: (loss_cd, loss_normal_align) — both scalar tensors.
    """
    def subsample(xyz, normals):
        if xyz.shape[1] > n_subsample:
            idx = torch.randperm(xyz.shape[1], device=xyz.device)[:n_subsample]
            return xyz[:, idx], normals[:, idx]
        return xyz, normals

    pred_xyz, pred_normals = subsample(pred_xyz, pred_normals)
    gt_xyz,   gt_normals   = subsample(gt_xyz,   gt_normals)

    dist = torch.cdist(pred_xyz.float(), gt_xyz.float())   # [B, n, m]

    # Chamfer on positions
    pred_nn_idx = dist.min(dim=2)[1]   # [B, n] — nearest gt for each pred
    gt_nn_idx   = dist.min(dim=1)[1]   # [B, m] — nearest pred for each gt
    loss_cd = dist.min(dim=2)[0].mean() + dist.min(dim=1)[0].mean()

    # Normal alignment at matched pairs (bidirectional)
    def gather_normals(normals, idx):
        # normals: [B, M, 3], idx: [B, N] → [B, N, 3]
        return torch.gather(normals, 1, idx.unsqueeze(-1).expand(-1, -1, 3))

    gt_matched   = gather_normals(gt_normals.float(),   pred_nn_idx)
    pred_matched = gather_normals(pred_normals.float(), gt_nn_idx)

    cos_pred = (pred_normals.float() * gt_matched).sum(-1)    # [B, n]
    cos_gt   = (gt_normals.float()   * pred_matched).sum(-1)  # [B, m]
    loss_normal = (1 - cos_pred).mean() + (1 - cos_gt).mean()

    return loss_cd, loss_normal


def _build_sdf_inputs(points, surface, use_eikonal, use_consistency,
                      use_normals=False):
    """Assemble the full query tensor for the SDF decoder.

    Surface queries are always appended last so that output[:, -S:] always
    indexes them regardless of which optional terms are active.

    When use_normals=True, GT-normal consistency is replaced by cross-decoder
    consistency (computed separately), so surface_for_norm is not needed.

    Returns:
        points_all:       [B, n_query + ..., 3] — full input to model
        surface_for_norm: surface clone with grad enabled (or None)
    """
    # GT-normal consistency needs grad-enabled surface queries; cross-decoder doesn't
    need_gt_consistency = use_consistency and not use_normals
    if need_gt_consistency:
        surface_for_norm = surface.clone().requires_grad_(True)
        if use_eikonal:
            points_all = torch.cat([points, surface.detach(), surface_for_norm], dim=1)
        else:
            points_all = torch.cat([points, surface_for_norm], dim=1)
    else:
        surface_for_norm = None
        points_all = torch.cat([points, surface.detach()], dim=1)
    return points_all, surface_for_norm


def sdf_occ_consistency(model, latent, occ_logits, alpha, resolution=64,
                        block_size=8192, lambda_normal=1.0):
    """SDF–Occupancy consistency: extract surface faces from occ grid, compute
    Chamfer + normal alignment with SDF, matching the PC↔SDF formulation.

    Extracts surface faces (grid cell boundaries where occ changes) and for each
    face computes: SDF(center)² + λ * ||face_normal - ∇SDF/||∇SDF||||²,
    weighted by edge sharpness (confidence in the occupancy boundary).

    This avoids pulling the SDF's far-field behavior, focusing only on the surface.

    Args:
        model:      model (or model.module for DDP) — needs .sdf_decoder
        latent:     [B, latent_dim] encoder output
        occ_logits: [B, 1, R_occ, R_occ, R_occ] occupancy decoder logits
        alpha:      (unused, kept for config compatibility)
        resolution: grid resolution (used for matching occ_logits if needed)
        block_size: chunk size for SDF queries
        lambda_normal: weight for normal alignment term

    Returns:
        loss:        scalar loss (SDF² + λ*norm_align, weighted by sharpness)
        mean_pseudo: mean SDF at face centers (for logging)
    """
    B = latent.shape[0]
    device = latent.device
    R = occ_logits.shape[-1]  # Use actual occ grid resolution

    # Parse occ probabilities
    o_prob = torch.sigmoid(occ_logits.squeeze(1))  # [B, R, R, R]

    # Extract surface faces where occupancy changes. Build all face centers/normals
    # as tensors (no Python loops), then top-k sample the sharpest boundaries.
    # Face geometry is batch-independent; only weights vary per batch item.
    grid_coords = torch.linspace(-1, 1, R, device=device)
    mids = (grid_coords[:-1] + grid_coords[1:]) / 2  # [R-1] midpoints (same for all axes)
    n_faces_target = 2048  # Target face count per batch item

    # X-axis boundaries: centers shape [R-1, R, R, 3]
    x_c = torch.stack([
        mids[:, None, None].expand(R-1, R, R),
        grid_coords[None, :, None].expand(R-1, R, R),
        grid_coords[None, None, :].expand(R-1, R, R),
    ], dim=-1).reshape(-1, 3)                                          # [(R-1)*R*R, 3]
    x_n = torch.zeros_like(x_c); x_n[:, 0] = 1.0
    x_w = (o_prob[:, 1:, :, :] - o_prob[:, :-1, :, :]).abs().reshape(B, -1)  # [B, (R-1)*R*R]

    # Y-axis boundaries: centers shape [R, R-1, R, 3]
    y_c = torch.stack([
        grid_coords[:, None, None].expand(R, R-1, R),
        mids[None, :, None].expand(R, R-1, R),
        grid_coords[None, None, :].expand(R, R-1, R),
    ], dim=-1).reshape(-1, 3)                                          # [R*(R-1)*R, 3]
    y_n = torch.zeros_like(y_c); y_n[:, 1] = 1.0
    y_w = (o_prob[:, :, 1:, :] - o_prob[:, :, :-1, :]).abs().reshape(B, -1)  # [B, R*(R-1)*R]

    # Z-axis boundaries: centers shape [R, R, R-1, 3]
    z_c = torch.stack([
        grid_coords[:, None, None].expand(R, R, R-1),
        grid_coords[None, :, None].expand(R, R, R-1),
        mids[None, None, :].expand(R, R, R-1),
    ], dim=-1).reshape(-1, 3)                                          # [R*R*(R-1), 3]
    z_n = torch.zeros_like(z_c); z_n[:, 2] = 1.0
    z_w = (o_prob[:, :, :, 1:] - o_prob[:, :, :, :-1]).abs().reshape(B, -1)  # [B, R*R*(R-1)]

    all_centers = torch.cat([x_c, y_c, z_c], dim=0)         # [N_all, 3]
    all_normals = torch.cat([x_n, y_n, z_n], dim=0)         # [N_all, 3]
    all_weights = torch.cat([x_w, y_w, z_w], dim=1)         # [B, N_all]

    # Top-k by sharpness, batched
    n_sample = min(all_centers.shape[0], n_faces_target)
    _, idx = torch.topk(all_weights, n_sample, dim=1)        # [B, n_sample]
    face_centers = all_centers[idx]                          # [B, n_sample, 3]
    face_normals = all_normals[idx]                          # [B, n_sample, 3]
    face_weights = all_weights.gather(1, idx)                # [B, n_sample]

    # Query SDF at face centers with gradient
    face_centers = face_centers.detach().clone().requires_grad_(True)
    sdf_decoder = model.module.sdf_decoder if hasattr(model, 'module') else model.sdf_decoder

    n_faces = face_centers.shape[1]
    sdf_chunks = []
    for i in range(0, n_faces, block_size):
        sdf_chunks.append(sdf_decoder(latent, face_centers[:, i:i+block_size]))
    sdf_at_faces = torch.cat(sdf_chunks, dim=1)  # [B, n_faces]

    # Compute SDF gradient at face centers
    grad = points_gradient(face_centers, sdf_at_faces)  # [B, n_faces, 3]
    grad_unit = grad / (grad.norm(dim=-1, keepdim=True) + 1e-8)

    # Consistency loss: SDF² + λ * normal alignment, weighted by sharpness
    loss_sdf = (sdf_at_faces ** 2) * face_weights  # [B, n_faces]
    loss_norm = (face_normals - grad_unit).pow(2).sum(dim=-1) * face_weights  # [B, n_faces]

    loss = (loss_sdf.mean() + lambda_normal * loss_norm.mean())

    return loss, sdf_at_faces.detach().mean()


def sdf_occ_margin_consistency(model, latent, occ_logits, margin,
                               n_samples=4096, sharpness=20.0,
                               block_size=8192, boundary_bias_floor=0.01,
                               detach_sdf=False):
    """SDF-Occ hinge-margin consistency (bidirectional).

    For each sampled voxel the SDF sign must agree with the occ decoder's sign
    outside a ±margin dead-zone. Uses a soft tanh target so gradient flows to
    both decoders through the shared latent:
        target = tanh(sharpness * (0.5 - occ_prob))   (→ +1 outside, -1 inside)
        loss   = ReLU(margin - target * sdf_pred).mean()

    With sharpness ≈ 20 the target saturates to ±1 a few percent away from
    p=0.5, matching a hard sign() everywhere except a thin boundary band —
    and inside that band the target shrinks, so a wrong-sign SDF can pull
    the occ decoder toward the correct probability (and vice versa).

    Sampling is biased toward the occ boundary via multinomial weights
    proportional to (4 * p * (1-p) + floor), so boundary voxels (p≈0.5) are
    preferred while far-field voxels still get coverage. Sampling itself is
    non-differentiable, but the gathered occ_prob values carry gradient into
    the target term.

    Args:
        latent:      [B, latent_dim]
        occ_logits:  [B, 1, R, R, R]
        margin:      hinge margin in world-space units (≈ 2 / R for unit cube)
        sharpness:   tanh scale; larger = closer to hard sign()
    Returns:
        loss:     scalar hinge loss
        abs_mean: mean |SDF| at sampled voxels (for logging)
    """
    B = latent.shape[0]
    device = latent.device
    R = occ_logits.shape[-1]

    coords = torch.linspace(-1 + 1.0 / R, 1 - 1.0 / R, R, device=device)
    xx, yy, zz = torch.meshgrid(coords, coords, coords, indexing='ij')
    voxel_centers = torch.stack([xx, yy, zz], dim=-1).reshape(-1, 3)  # [R^3, 3]

    occ_prob = torch.sigmoid(occ_logits.squeeze(1)).reshape(B, -1)    # [B, R^3]

    sample_w = (4.0 * occ_prob * (1.0 - occ_prob) + boundary_bias_floor).detach()
    idx = torch.multinomial(sample_w, n_samples, replacement=True)    # [B, n_samples]

    sampled_pts = voxel_centers[idx]                                   # [B, n, 3]
    sampled_occ = torch.gather(occ_prob, 1, idx)                       # [B, n] — carries grad
    target = torch.tanh(sharpness * (0.5 - sampled_occ))               # [B, n]

    sdf_decoder = model.module.sdf_decoder if hasattr(model, 'module') else model.sdf_decoder
    sdf_chunks = []
    for i in range(0, n_samples, block_size):
        sdf_chunks.append(sdf_decoder(latent, sampled_pts[:, i:i + block_size]))
    sdf_pred = torch.cat(sdf_chunks, dim=1)                            # [B, n]
    if detach_sdf:
        sdf_pred = sdf_pred.detach()                                   # occ-only gradient flow

    loss = F.relu(margin - target * sdf_pred).mean()
    return loss, sdf_pred.detach().abs().mean()


def sdf_occ_deadzone_consistency(model, latent, occ_logits, cell_width=None,
                                  n_samples=4096, sharpness=20.0,
                                  cell_mult=1.0, margin_mult=None,
                                  block_size=8192, detach_sdf=False):
    """SDF-Occ margin hinge with a resolution-aware dead zone (Qixing Huang).

    Near the surface, the voxel grid cannot resolve exact geometry, so SDF
    and occ are allowed to disagree within one cell. The dead-zone mask kills
    the loss at voxels where |sdf_pred| <= cell_mult * cell_width. Outside
    that band, a margin hinge enforces both correct sign AND |sdf_pred|
    beyond `margin_mult * cell_width` — so the loss stays non-trivial even
    when signs already agree, giving the optimizer something to push on.

    Loss formulation
    ----------------
        target = tanh(sharpness * (0.5 - occ_prob))       # soft sign ∈ (-1, +1)
        mask   = (|sdf_pred| > cell_mult * cell_width)    # detached dead-zone gate
        loss   = mean(relu(margin - target * sdf_pred) * mask)

    With margin_mult == cell_mult, the hinge is zero for any correct-sign
    voxel outside the dead zone, so the loss only fires on actual sign
    disagreements (pure sign-hinge behaviour — and can collapse to 0 on a
    warm-started model). With margin_mult > cell_mult, the hinge also pushes
    same-sign voxels to grow |sdf_pred| past `margin_mult * cell_width`,
    yielding continuous gradient signal post-warm-start.

    Compared to `sdf_occ_margin_consistency`:
    - Uniform (not boundary-biased) sampling; near-boundary voxels are
      handled by the dead-zone mask instead.
    - Dead zone gates the loss itself (address root cause) rather than
      relying on margin-on-product to dominate the noise.

    Args:
        latent:       [B, latent_dim]
        occ_logits:   [B, 1, R, R, R]
        cell_width:   cell width in world units; None → 2/R (one voxel)
        n_samples:    voxel centres sampled per batch item
        sharpness:    tanh scale for soft sign target (≈20 is near-hard)
        cell_mult:    dead-zone radius = cell_mult * cell_width
        margin_mult:  hinge margin = margin_mult * cell_width; None → cell_mult
                      (pure sign-hinge, loss=0 once signs agree)
        detach_sdf:   stop gradient through sdf_pred (note: encoder gradient
                      still flows via occ path; see CLAUDE.md design notes)
    Returns:
        loss:      scalar
        abs_mean:  mean |sdf_pred| at sampled voxels (for monitoring)
    """
    B = latent.shape[0]
    device = latent.device
    R = occ_logits.shape[-1]

    if cell_width is None:
        cell_width = 2.0 / R          # one voxel width in [-1, 1]³
    dead_zone = cell_mult * cell_width
    if margin_mult is None:
        margin_mult = cell_mult        # pure sign-hinge (back-compat)
    margin = margin_mult * cell_width

    # Voxel-centre coordinates, shared across batch
    coords = torch.linspace(-1 + 1.0 / R, 1 - 1.0 / R, R, device=device)
    xx, yy, zz = torch.meshgrid(coords, coords, coords, indexing='ij')
    voxel_centers = torch.stack([xx, yy, zz], dim=-1).reshape(-1, 3)   # [R³, 3]

    occ_prob = torch.sigmoid(occ_logits.squeeze(1)).reshape(B, -1)      # [B, R³]

    # Uniform sampling — no boundary bias. Near-boundary voxels are handled
    # by the dead zone; over-sampling them here would add noise, not signal.
    idx = torch.randint(0, R ** 3, (B, n_samples), device=device)       # [B, n]

    sampled_pts = voxel_centers[idx]                                     # [B, n, 3]
    sampled_occ = torch.gather(occ_prob, 1, idx)                         # [B, n] — carries grad
    target = torch.tanh(sharpness * (0.5 - sampled_occ))                 # [B, n]

    sdf_decoder = model.module.sdf_decoder if hasattr(model, 'module') else model.sdf_decoder
    sdf_chunks = []
    for i in range(0, n_samples, block_size):
        sdf_chunks.append(sdf_decoder(latent, sampled_pts[:, i:i + block_size]))
    sdf_pred = torch.cat(sdf_chunks, dim=1)                              # [B, n]
    if detach_sdf:
        sdf_pred = sdf_pred.detach()

    # Dead zone: zero gradient where the surface plausibly passes through the voxel.
    # Detached so the mask itself doesn't generate a gradient.
    mask = (sdf_pred.abs() > dead_zone).float().detach()                 # [B, n]

    # Margin hinge on signed product, gated by dead zone
    loss = (F.relu(margin - target * sdf_pred) * mask).mean()
    return loss, sdf_pred.detach().abs().mean()


def cross_decoder_consistency(model, latent, pc_pred, lambda_normal,
                              n_subsample=1024, bidirectional=False):
    """Cross-decoder consistency: align PC decoder normals with SDF gradients.

    Queries the SDF decoder at the PC decoder's predicted positions and
    compares the SDF gradient direction with the predicted surfel normals.

    Loss = f(p)² + λ * ||n_pred - ∇f/||∇f||||²

    Args:
        model:     model (or model.module for DDP) — needs .sdf_decoder
        latent:    [B, latent_dim] encoder output
        pc_pred:   [B, N, 6] predicted surfels (xyz + normals)
        lambda_normal: weight for normal alignment term
        n_subsample: subsample predicted points for memory efficiency
        bidirectional: if True, gradients flow to both SDF and PC decoders;
                       if False (default), only the SDF decoder is trained
    """
    pred_xyz     = pc_pred[:, :, :3]
    pred_normals = F.normalize(pc_pred[:, :, 3:], dim=-1)

    # Subsample for memory
    if pred_xyz.shape[1] > n_subsample:
        idx = torch.randperm(pred_xyz.shape[1], device=pred_xyz.device)[:n_subsample]
        pred_xyz     = pred_xyz[:, idx]
        pred_normals = pred_normals[:, idx]

    # xyz always detached+re-enabled: autograd needs leaf tensor for spatial gradient
    query_pts = pred_xyz.detach().clone().requires_grad_(True)

    # Query SDF decoder at predicted positions
    sdf_decoder = model.module.sdf_decoder if hasattr(model, 'module') else model.sdf_decoder
    lat = latent if bidirectional else latent.detach()
    sdf_at_pred = sdf_decoder(lat, query_pts)   # [B, n_subsample]

    # Compute SDF gradient w.r.t. query positions
    grad = points_gradient(query_pts, sdf_at_pred)           # [B, n_subsample, 3]
    grad_unit = grad / (grad.norm(dim=-1, keepdim=True) + 1e-8)

    # Bidirectional: keep pred_normals in graph so PC decoder gets gradient signal
    normals = pred_normals if bidirectional else pred_normals.detach()
    norm_align = (normals - grad_unit).pow(2).sum(dim=-1).mean()

    loss = sdf_at_pred.pow(2).mean() + lambda_normal * norm_align
    return loss, norm_align


def _latent_grad_norm(loss, latent):
    """L2 norm of ∂loss/∂latent. Probes how hard `loss` pulls the shared encoder
    output — the fair comparison across loss terms. Returns 0.0 if the loss
    doesn't actually touch `latent` (e.g. non-bidirectional cross-consistency
    detaches it, in which case this is a useful signal in itself).
    """
    if loss is None:
        return 0.0
    g = torch.autograd.grad(loss, latent, retain_graph=True, allow_unused=True)[0]
    return 0.0 if g is None else g.detach().float().norm().item()


def _compute_sdf_losses(output, labels, points, n_query, n_surf, n_vol,
                        criterion, lambda_near, lambda_eikonal,
                        use_eikonal, use_consistency, sdf_clamp,
                        surface_for_norm, surface_normals, lambda_normal,
                        use_normals=False):
    """Compute all SDF-related losses.

    Args:
        output:    model SDF output  [B, n_query + ..., 1] or [B, N]
        labels:    ground-truth SDF  [B, n_query]
        points:    vol+near query points (with grad if use_eikonal)
        n_query:   number of vol+near points  (= points.shape[1])
        n_surf:    number of surface points   (= surface.shape[1])
        n_vol:     number of vol points (first n_vol of the query)
        use_normals: if True, skip GT-normal consistency (cross-decoder handles it)

    Returns dict with keys: vol, near, surface, sdf (total),
    and optionally: eikonal, consistency, norm_align.
    """
    losses = {}

    # Eikonal regularisation: ||grad_f|| = 1 on vol+near points
    if use_eikonal:
        grad = points_gradient(points, output[:, :n_query])
        losses['eikonal'] = (grad.norm(2, dim=-1) - 1).pow(2).mean()

    # Vol + near SDF L1 (with optional DeepSDF clamping)
    out_vol,  gt_vol  = output[:, :n_vol],       labels[:, :n_vol]
    out_near, gt_near = output[:, n_vol:n_query], labels[:, n_vol:n_query]
    if sdf_clamp is not None:
        out_vol  = out_vol.clamp(-sdf_clamp,  sdf_clamp);  gt_vol  = gt_vol.clamp(-sdf_clamp,  sdf_clamp)
        out_near = out_near.clamp(-sdf_clamp, sdf_clamp);  gt_near = gt_near.clamp(-sdf_clamp, sdf_clamp)
    losses['vol']  = criterion(out_vol,  gt_vol)
    losses['near'] = criterion(out_near, gt_near)

    # Surface SDF ≈ 0  (surface queries are always the last n_surf outputs)
    sdf_surf = output[:, -n_surf:]
    losses['surface'] = sdf_surf.abs().mean()

    # GT-normal consistency: f(p)^2 + lambda * ||n_gt - grad_f / ||grad_f|| ||^2
    # Skipped when use_normals=True — cross_decoder_consistency handles it instead.
    if use_consistency and not use_normals:
        grad_surf = points_gradient(surface_for_norm, sdf_surf)
        grad_unit = grad_surf / (grad_surf.norm(dim=-1, keepdim=True) + 1e-8)
        losses['norm_align']  = (surface_normals - grad_unit).pow(2).sum(dim=-1).mean()
        losses['consistency'] = sdf_surf.pow(2).mean() + lambda_normal * losses['norm_align']

    # Combine into total SDF loss
    total = losses['vol'] + lambda_near * losses['near'] + losses['surface']
    if use_eikonal:
        total = total + lambda_eikonal * losses['eikonal']
    if 'consistency' in losses:
        total = total + losses['consistency']
    losses['sdf'] = total

    return losses


# ── Training / validation loops ────────────────────────────────────────────────

def train_one_epoch(model: torch.nn.Module, criterion: torch.nn.Module,
                    data_loader: Iterable, optimizer: torch.optim.Optimizer,
                    device: torch.device, epoch: int, loss_scaler, max_norm: float = 0,
                    log_writer=None, args=None):
    model.train(True)
    metric_logger = misc.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', misc.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    header = 'Epoch: [{}]'.format(epoch)
    print_freq = 20

    accum_iter       = args.train.accum_iter
    active           = set(args.decoder.active)
    lambda_near      = args.decoder.lambda_near
    lambda_eikonal   = args.decoder.lambda_eikonal
    n_vol            = args.decoder.n_vol
    lambda_pc        = args.decoder.lambda_pc
    lambda_normal_pc = args.decoder.lambda_normal_pc
    use_eikonal      = args.decoder.use_eikonal
    sdf_clamp        = args.decoder.sdf_clamp
    use_consistency  = args.decoder.use_consistency
    use_occ          = getattr(args.decoder, 'voxel_resolution', 0) > 0
    lambda_occ       = getattr(args.decoder, 'lambda_occ', 1.0)
    occ_criterion    = torch.nn.BCEWithLogitsLoss() if use_occ else None
    consistency_start_epoch = getattr(args.decoder, 'consistency_start_epoch', 0)
    consistency_ramp_epochs = getattr(args.decoder, 'consistency_ramp_epochs', 0)
    # Only activate consistency loss once we've reached the start epoch
    if use_consistency and epoch < consistency_start_epoch:
        use_consistency = False
    lambda_normal    = args.decoder.lambda_normal
    # SDF-Occ consistency config
    sdf_occ_cons_type  = getattr(args.decoder, 'sdf_occ_consistency_type', 'chamfer')
    sdf_occ_cons_start = getattr(args.decoder, 'sdf_occ_consistency_start_epoch', 500)
    sdf_occ_cons_end   = getattr(args.decoder, 'sdf_occ_consistency_end_epoch', 99999)
    sdf_occ_cons_weight = getattr(args.decoder, 'sdf_occ_consistency_weight',
                                  getattr(args.decoder, 'lambda_consistency', 1.0))
    # Chamfer-type specific
    alpha_start = getattr(args.decoder, 'alpha_start', 5.0)
    alpha_end = getattr(args.decoder, 'alpha_end', 50.0)
    alpha_anneal_epochs = getattr(args.decoder, 'alpha_anneal_epochs', 500)
    # Margin-type specific (default margin = one voxel cell width in [-1,1]³)
    _R = getattr(args.decoder, 'voxel_resolution', 64) or 64
    sdf_occ_margin = getattr(args.decoder, 'sdf_occ_margin', None)
    if sdf_occ_margin is None:
        sdf_occ_margin = 2.0 / _R
    sdf_occ_margin_n_samples = getattr(args.decoder, 'sdf_occ_margin_n_samples', 4096)
    sdf_occ_margin_sharpness = getattr(args.decoder, 'sdf_occ_margin_sharpness', 20.0)
    sdf_occ_margin_detach_sdf = getattr(args.decoder, 'sdf_occ_margin_detach_sdf', False)
    # Deadzone-type specific
    sdf_occ_deadzone_n_samples  = getattr(args.decoder, 'sdf_occ_deadzone_n_samples', 4096)
    sdf_occ_deadzone_sharpness  = getattr(args.decoder, 'sdf_occ_deadzone_sharpness', 20.0)
    sdf_occ_deadzone_cell_mult  = getattr(args.decoder, 'sdf_occ_deadzone_cell_mult', 1.0)
    sdf_occ_deadzone_margin_mult = getattr(args.decoder, 'sdf_occ_deadzone_margin_mult', None)
    sdf_occ_deadzone_detach_sdf = getattr(args.decoder, 'sdf_occ_deadzone_detach_sdf', False)
    use_sdf_occ_cons = (use_occ and 'sdf' in active and 'occ' in active
                        and sdf_occ_cons_start <= epoch < sdf_occ_cons_end)
    alpha = None
    if use_sdf_occ_cons and sdf_occ_cons_type == 'chamfer':
        epochs_since = epoch - sdf_occ_cons_start
        alpha = (alpha_start + (alpha_end - alpha_start) * (epochs_since / alpha_anneal_epochs)
                 if epochs_since < alpha_anneal_epochs else alpha_end)
    use_normals      = args.model.use_normals
    bidirectional_consistency = getattr(args.decoder, 'bidirectional_consistency', False)
    lambda_consistency = getattr(args.decoder, 'lambda_consistency', 1.0)
    # Gradual ramp: linearly increase lambda_consistency over ramp period
    if use_consistency and consistency_ramp_epochs > 0:
        epochs_since_start = epoch - consistency_start_epoch
        if epochs_since_start < consistency_ramp_epochs:
            lambda_consistency = lambda_consistency * (epochs_since_start / consistency_ramp_epochs)

    _opts = optimizer if isinstance(optimizer, (list, tuple)) else [optimizer]
    for _opt in _opts:
        _opt.zero_grad()

    if log_writer is not None:
        print('log_dir: {}'.format(log_writer.log_dir))

    for data_iter_step, (points, labels, surface, gt_pc, surface_normals, gt_normals, _, _, occ_gt_grid) in enumerate(
            metric_logger.log_every(data_loader, print_freq, header)):

        if data_iter_step % accum_iter == 0:
            lr_sched.adjust_learning_rate(
                optimizer, data_iter_step / len(data_loader) + epoch, args)

        points          = points.to(device, non_blocking=True)
        labels          = labels.to(device, non_blocking=True)
        surface         = surface.to(device, non_blocking=True)
        gt_pc           = gt_pc.to(device, non_blocking=True)
        surface_normals = surface_normals.to(device, non_blocking=True)
        gt_normals      = gt_normals.to(device, non_blocking=True)
        if use_occ:
            occ_gt_grid = occ_gt_grid.to(device, non_blocking=True)

        # Build encoder input: xyz only, or xyz+normals (surfels)
        surface_enc = torch.cat([surface, surface_normals], dim=-1) if use_normals else surface

        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=False):

            if 'sdf' in active:
                if use_eikonal:
                    points = points.requires_grad_(True)
                points_all, surface_for_norm = _build_sdf_inputs(
                    points, surface, use_eikonal, use_consistency, use_normals)
                outputs    = model(surface_enc, points_all, active=active)
                sdf_losses = _compute_sdf_losses(
                    outputs['o'], labels, points,
                    n_query=points.shape[1], n_surf=surface.shape[1], n_vol=n_vol,
                    criterion=criterion, lambda_near=lambda_near, lambda_eikonal=lambda_eikonal,
                    use_eikonal=use_eikonal, use_consistency=use_consistency,
                    sdf_clamp=sdf_clamp,
                    surface_for_norm=surface_for_norm,
                    surface_normals=surface_normals,
                    lambda_normal=lambda_normal,
                    use_normals=use_normals,
                )
            else:
                outputs = model(surface_enc, queries=None, active=active)
                sdf_losses = {}

            if 'pc' in active:
                pc_pred = outputs['pc']
                if use_normals:
                    pc_normals = F.normalize(pc_pred[:, :, 3:], dim=-1)
                    loss_chamfer, loss_normal_pc = surfel_loss(
                        pc_pred[:, :, :3], pc_normals,
                        gt_pc, gt_normals)
                    loss_pc = loss_chamfer + lambda_normal_pc * loss_normal_pc
                else:
                    loss_chamfer = chamfer_loss(pc_pred[:, :, :3], gt_pc)
                    loss_normal_pc = None
                    loss_pc = loss_chamfer

            # Occupancy decoder loss: dense BCE over full R³ grid
            loss_occ = None
            if 'occ' in active and use_occ and 'occ' in outputs:
                occ_logits = outputs['occ']          # [B, 1, R, R, R]
                occ_target = occ_gt_grid.unsqueeze(1) # [B, 1, R, R, R]
                loss_occ = occ_criterion(occ_logits, occ_target)

            # Cross-decoder consistency: use predicted surfel normals
            # instead of GT normals to align SDF gradients with PC decoder
            cross_consistency_loss = None
            if use_consistency and use_normals and 'pc' in active and 'sdf' in active:
                cross_consistency_loss, cross_norm_align = cross_decoder_consistency(
                    model, outputs['latent'], outputs['pc'],
                    lambda_normal=lambda_normal,
                    bidirectional=bidirectional_consistency,
                )

            # SDF-Occ consistency: dispatch on type
            sdf_occ_cons_loss = None
            sdf_occ_pseudo_mean = None
            if use_sdf_occ_cons and 'occ' in outputs:
                occ_log = outputs['occ']
                if sdf_occ_cons_type == 'margin':
                    sdf_occ_cons_loss, sdf_occ_pseudo_mean = sdf_occ_margin_consistency(
                        model, outputs['latent'], occ_log,
                        margin=sdf_occ_margin,
                        n_samples=sdf_occ_margin_n_samples,
                        sharpness=sdf_occ_margin_sharpness,
                        detach_sdf=sdf_occ_margin_detach_sdf,
                    )
                elif sdf_occ_cons_type == 'deadzone':
                    sdf_occ_cons_loss, sdf_occ_pseudo_mean = sdf_occ_deadzone_consistency(
                        model, outputs['latent'], occ_log,
                        n_samples=sdf_occ_deadzone_n_samples,
                        sharpness=sdf_occ_deadzone_sharpness,
                        cell_mult=sdf_occ_deadzone_cell_mult,
                        margin_mult=sdf_occ_deadzone_margin_mult,
                        detach_sdf=sdf_occ_deadzone_detach_sdf,
                    )
                else:  # 'chamfer' (default)
                    sdf_occ_cons_loss, sdf_occ_pseudo_mean = sdf_occ_consistency(
                        model, outputs['latent'], occ_log, alpha,
                        resolution=getattr(args.decoder, 'voxel_resolution', 64),
                        lambda_normal=lambda_normal,
                    )

            # Assemble total loss from active decoders
            loss = None
            if 'sdf' in active:
                loss = sdf_losses['sdf']
            if 'pc' in active:
                loss = loss_pc if loss is None else loss + lambda_pc * loss_pc
            if loss_occ is not None:
                loss = lambda_occ * loss_occ if loss is None else loss + lambda_occ * loss_occ
            if cross_consistency_loss is not None:
                loss = loss + lambda_consistency * cross_consistency_loss
            if sdf_occ_cons_loss is not None:
                loss = loss + sdf_occ_cons_weight * sdf_occ_cons_loss

        loss_value = loss.item()
        if not math.isfinite(loss_value):
            print("Loss is {}, stopping training".format(loss_value))
            sys.exit(1)

        # Per-loss grad norms wrt the shared latent (debug). Must run BEFORE
        # backward — the scaler frees the graph. Gated by flag + stride to
        # keep cost low (one autograd.grad per loss term on logging steps only).
        grad_norms = None
        log_grad_norms = getattr(args.decoder, 'log_grad_norms', False)
        if (log_grad_norms and log_writer is not None
                and (data_iter_step + 1) % (accum_iter * print_freq) == 0
                and 'latent' in outputs):
            latent = outputs['latent']
            grad_norms = {}
            if sdf_losses:
                # Break SDF down so we can see if eikonal / recon dominate individually
                grad_norms['sdf_vol']     = _latent_grad_norm(sdf_losses['vol'], latent)
                grad_norms['sdf_near']    = _latent_grad_norm(lambda_near * sdf_losses['near'], latent)
                grad_norms['sdf_surface'] = _latent_grad_norm(sdf_losses['surface'], latent)
                if use_eikonal:
                    grad_norms['sdf_eikonal'] = _latent_grad_norm(
                        lambda_eikonal * sdf_losses['eikonal'], latent)
            if 'pc' in active:
                grad_norms['pc'] = _latent_grad_norm(lambda_pc * loss_pc, latent)
            if loss_occ is not None:
                grad_norms['occ'] = _latent_grad_norm(lambda_occ * loss_occ, latent)
            if cross_consistency_loss is not None:
                grad_norms['cross_cons'] = _latent_grad_norm(
                    lambda_consistency * cross_consistency_loss, latent)
            if sdf_occ_cons_loss is not None:
                grad_norms['sdf_occ_cons'] = _latent_grad_norm(
                    sdf_occ_cons_weight * sdf_occ_cons_loss, latent)

        loss /= accum_iter
        loss_scaler(loss, optimizer, clip_grad=max_norm,
                    parameters=model.parameters(), create_graph=False,
                    update_grad=(data_iter_step + 1) % accum_iter == 0)
        if (data_iter_step + 1) % accum_iter == 0:
            for _opt in _opts:
                _opt.zero_grad()

        torch.cuda.synchronize()

        metric_logger.update(loss=loss_value)
        if sdf_losses:
            metric_logger.update(loss_vol=sdf_losses['vol'].item(),
                                 loss_near=sdf_losses['near'].item(),
                                 loss_surface=sdf_losses['surface'].item())
            if use_eikonal:
                metric_logger.update(loss_eikonal=sdf_losses['eikonal'].item())
            if 'consistency' in sdf_losses:
                metric_logger.update(loss_consistency=sdf_losses['consistency'].item(),
                                     loss_norm_align=sdf_losses['norm_align'].item())
        if 'pc' in active:
            metric_logger.update(loss_chamfer=loss_chamfer.item())
            if use_normals and loss_normal_pc is not None:
                metric_logger.update(loss_normal_pc=loss_normal_pc.item())
        if cross_consistency_loss is not None:
            metric_logger.update(loss_cross_consistency=cross_consistency_loss.item(),
                                 loss_cross_norm_align=cross_norm_align.item())
        if loss_occ is not None:
            metric_logger.update(loss_occ=loss_occ.item())
        if sdf_occ_cons_loss is not None:
            metric_logger.update(loss_sdf_occ_cons=sdf_occ_cons_loss.item(),
                                 sdf_occ_pseudo_mean=sdf_occ_pseudo_mean.item())
            if alpha is not None:
                metric_logger.update(sdf_occ_alpha=alpha)

        max_lr = max(g["lr"] for opt in _opts for g in opt.param_groups)
        metric_logger.update(lr=max_lr)

        loss_value_reduce = misc.all_reduce_mean(loss_value)
        if log_writer is not None and (data_iter_step + 1) % accum_iter == 0:
            epoch_1000x = int((data_iter_step / len(data_loader) + epoch) * 1000)
            log_writer.add_scalar('train/loss', loss_value_reduce, epoch_1000x)
            log_writer.add_scalar('train/lr',   max_lr,            epoch_1000x)
            if sdf_losses:
                log_writer.add_scalar('train/loss_vol',     sdf_losses['vol'].item(),     epoch_1000x)
                log_writer.add_scalar('train/loss_near',    sdf_losses['near'].item(),    epoch_1000x)
                log_writer.add_scalar('train/loss_surface', sdf_losses['surface'].item(), epoch_1000x)
                if use_eikonal:
                    log_writer.add_scalar('train/loss_eikonal',    sdf_losses['eikonal'].item(),    epoch_1000x)
                if 'consistency' in sdf_losses:
                    log_writer.add_scalar('train/loss_consistency', sdf_losses['consistency'].item(), epoch_1000x)
                    log_writer.add_scalar('train/loss_norm_align',  sdf_losses['norm_align'].item(),  epoch_1000x)
            if 'pc' in active:
                log_writer.add_scalar('train/loss_chamfer', loss_chamfer.item(), epoch_1000x)
                if use_normals and loss_normal_pc is not None:
                    log_writer.add_scalar('train/loss_normal_pc', loss_normal_pc.item(), epoch_1000x)
            if cross_consistency_loss is not None:
                log_writer.add_scalar('train/loss_cross_consistency', cross_consistency_loss.item(), epoch_1000x)
                log_writer.add_scalar('train/loss_cross_norm_align', cross_norm_align.item(), epoch_1000x)
            if loss_occ is not None:
                log_writer.add_scalar('train/loss_occ', loss_occ.item(), epoch_1000x)
            if sdf_occ_cons_loss is not None:
                log_writer.add_scalar('train/loss_sdf_occ_cons', sdf_occ_cons_loss.item(), epoch_1000x)
                log_writer.add_scalar('train/sdf_occ_pseudo_mean', sdf_occ_pseudo_mean.item(), epoch_1000x)
                if alpha is not None:
                    log_writer.add_scalar('train/sdf_occ_alpha', alpha, epoch_1000x)
            if grad_norms is not None:
                for k, v in grad_norms.items():
                    log_writer.add_scalar(f'train/grad_norm_{k}', v, epoch_1000x)

    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


@torch.no_grad()
def val_one_epoch(model: torch.nn.Module, criterion: torch.nn.Module,
                  data_loader: Iterable, device: torch.device, epoch: int,
                  log_writer=None, args=None):
    """Validation pass — no gradient-based losses (eikonal/consistency)."""
    model.eval()
    metric_logger = misc.MetricLogger(delimiter="  ")
    header = 'Val Epoch: [{}]'.format(epoch)
    print_freq = 20

    active       = set(args.decoder.active)
    lambda_pc    = args.decoder.lambda_pc
    sdf_clamp    = args.decoder.sdf_clamp
    use_normals  = args.model.use_normals
    use_occ      = getattr(args.decoder, 'voxel_resolution', 0) > 0
    lambda_occ   = getattr(args.decoder, 'lambda_occ', 1.0)
    occ_criterion = torch.nn.BCEWithLogitsLoss() if use_occ else None

    for points, labels, surface, gt_pc, surface_normals, gt_normals, _, _, occ_gt_grid in metric_logger.log_every(
            data_loader, print_freq, header):

        points          = points.to(device, non_blocking=True)
        labels          = labels.to(device, non_blocking=True)
        surface         = surface.to(device, non_blocking=True)
        gt_pc           = gt_pc.to(device, non_blocking=True)
        surface_normals = surface_normals.to(device, non_blocking=True)
        gt_normals      = gt_normals.to(device, non_blocking=True)
        if use_occ:
            occ_gt_grid = occ_gt_grid.to(device, non_blocking=True)

        surface_enc = torch.cat([surface, surface_normals], dim=-1) if use_normals else surface

        # Val split: points = near_points only [B, 1024, 3]
        n_query    = points.shape[1]
        if 'sdf' in active:
            points_all = torch.cat([points, surface.detach()], dim=1)
            outputs    = model(surface_enc, points_all, active=active)
        else:
            outputs    = model(surface_enc, queries=None, active=active)

        loss_value = 0.0

        if 'sdf' in active:
            output = outputs['o']
            out_near, gt_near = output[:, :n_query], labels[:, :n_query]
            if sdf_clamp is not None:
                out_near = out_near.clamp(-sdf_clamp, sdf_clamp)
                gt_near  = gt_near.clamp(-sdf_clamp, sdf_clamp)
            loss_near    = criterion(out_near, gt_near)
            loss_surface = output[:, n_query:].abs().mean()
            loss_value  += (10 * loss_near + loss_surface).item()
            metric_logger.update(loss_near=loss_near.item(),
                                 loss_surface=loss_surface.item())

        if 'pc' in active:
            pc_pred = outputs['pc']
            if use_normals:
                pc_normals = F.normalize(pc_pred[:, :, 3:], dim=-1)
                loss_chamfer, loss_normal_pc = surfel_loss(
                    pc_pred[:, :, :3], pc_normals, gt_pc, gt_normals)
                metric_logger.update(loss_normal_pc=loss_normal_pc.item())
            else:
                loss_chamfer = chamfer_loss(pc_pred[:, :, :3], gt_pc)
            loss_value += lambda_pc * loss_chamfer.item()
            metric_logger.update(loss_chamfer=loss_chamfer.item())

        if 'occ' in active and use_occ and 'occ' in outputs:
            occ_logits = outputs['occ']              # [B, 1, R, R, R]
            occ_target = occ_gt_grid.unsqueeze(1)     # [B, 1, R, R, R]
            loss_vx = occ_criterion(occ_logits, occ_target).item()
            loss_value += lambda_occ * loss_vx
            metric_logger.update(loss_occ=loss_vx)
            # IoU: quick per-batch estimate to catch occ decoder collapse early
            with torch.no_grad():
                pred = (torch.sigmoid(occ_logits) > 0.5)
                gt   = occ_target > 0.5
                inter = (pred & gt).float().sum()
                union = (pred | gt).float().sum()
                iou = (inter / union).item() if union > 0 else 1.0
            metric_logger.update(occ_iou=iou)

        metric_logger.update(loss=loss_value)

    metric_logger.synchronize_between_processes()
    print("Val stats:", metric_logger)

    stats = {k: meter.global_avg for k, meter in metric_logger.meters.items()}

    if log_writer is not None:
        log_writer.add_scalar('val/loss', stats['loss'], epoch)
        if 'loss_near' in stats:
            log_writer.add_scalar('val/loss_near',    stats['loss_near'],    epoch)
            log_writer.add_scalar('val/loss_surface', stats['loss_surface'], epoch)
        if 'loss_chamfer' in stats:
            log_writer.add_scalar('val/loss_chamfer', stats['loss_chamfer'], epoch)
        if 'loss_occ' in stats:
            log_writer.add_scalar('val/loss_occ', stats['loss_occ'], epoch)
        if 'occ_iou' in stats:
            log_writer.add_scalar('val/occ_iou', stats['occ_iou'], epoch)

    return stats
