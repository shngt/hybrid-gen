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


def multihead_pc_loss(pc_heads, gt_pc, gt_normals=None, use_normals=False):
    """Per-head PC loss (arXiv 2505.19057 Eq. 5): mean over heads of the
    bidirectional Chamfer (or surfel loss) between each head's output and the
    FULL GT cloud, so every head must cover the whole shape.

    Normals are normalized per head — do not slice them off a concatenated
    cloud, the per-head NN matching differs.

    Returns: (loss_chamfer, loss_normal_pc | None, cd_per_head, nl_per_head)
    """
    cd_list, nl_list = [], []
    for h in pc_heads:
        if use_normals:
            h_normals = F.normalize(h[:, :, 3:], dim=-1)
            cd, nl = surfel_loss(h[:, :, :3], h_normals, gt_pc, gt_normals)
            nl_list.append(nl)
        else:
            cd = chamfer_loss(h[:, :, :3], gt_pc)
        cd_list.append(cd)
    loss_chamfer   = torch.stack(cd_list).mean()
    loss_normal_pc = torch.stack(nl_list).mean() if nl_list else None
    return loss_chamfer, loss_normal_pc, cd_list, nl_list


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
                        block_size=8192, lambda_normal=1.0, dead_zone=0.0):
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

    # Consistency loss: SDF² + λ * normal alignment, weighted by sharpness.
    # Dead zone: suppress loss where |SDF| < dead_zone (discretization error band).
    dz_mask = (sdf_at_faces.abs().detach() > dead_zone).float() if dead_zone > 0.0 else 1.0
    loss_sdf = (sdf_at_faces ** 2) * face_weights * dz_mask  # [B, n_faces]
    loss_norm = (face_normals - grad_unit).pow(2).sum(dim=-1) * face_weights * dz_mask  # [B, n_faces]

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

    # Match preprocess_shapenet.py — corner grid linspace(-1, 1, R). The occ
    # decoder was trained so voxel (i,j,k) corresponds to this world point.
    coords = torch.linspace(-1.0, 1.0, R, device=device)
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
                                  block_size=8192, detach_sdf=False,
                                  target_space='logit', logit_scale=5.0):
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

    Target-space variants (`target_space`)
    --------------------------------------
    - 'prob'  (default): target = tanh(sharpness * (0.5 - occ_prob)). The
              chain rule introduces a σ' factor that is small at confident
              probabilities (occ_prob → 0/1) AND a sech² factor that is also
              small there — double saturation kills the gradient on the OCC
              decoder exactly at confidently-wrong voxels, leaving SDF as the
              only correctable side (mesh-contraction failure mode).
    - 'logit': target = clamp(-occ_logit / logit_scale, -1, 1). Linear in
              `occ_logit` over [-logit_scale, +logit_scale] — gradient on
              occ_logit is a constant (-1/logit_scale) inside the band, so
              moderately-wrong voxels (e.g. occ_prob=0.8, logit≈1.4) get a
              healthy update on OCC instead of vanishing through the σ·sech²
              chain. Only voxels with |occ_logit| > logit_scale saturate.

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
        target_space: 'prob' (default, back-compat) or 'logit'.
        logit_scale:  scale for logit-space target (only used when
                      target_space='logit'). Larger ⇒ wider linear region,
                      smaller per-voxel gradient magnitude.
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

    # Match preprocess_shapenet.py — corner grid linspace(-1, 1, R). The occ
    # decoder was trained so voxel (i,j,k) corresponds to this world point.
    coords = torch.linspace(-1.0, 1.0, R, device=device)
    xx, yy, zz = torch.meshgrid(coords, coords, coords, indexing='ij')
    voxel_centers = torch.stack([xx, yy, zz], dim=-1).reshape(-1, 3)   # [R³, 3]

    occ_logit_flat = occ_logits.squeeze(1).reshape(B, -1)               # [B, R³]

    # Uniform sampling — no boundary bias. Near-boundary voxels are handled
    # by the dead zone; over-sampling them here would add noise, not signal.
    idx = torch.randint(0, R ** 3, (B, n_samples), device=device)       # [B, n]

    sampled_pts = voxel_centers[idx]                                     # [B, n, 3]
    sampled_logit = torch.gather(occ_logit_flat, 1, idx)                # [B, n] — carries grad
    if target_space == 'logit':
        # Linear in occ_logit over [-logit_scale, +logit_scale]; gradient on
        # occ_logit is constant (-1/logit_scale) inside, zero outside. Avoids
        # the σ·sech² double saturation of the prob-space variant.
        target = torch.clamp(-sampled_logit / logit_scale, -1.0, 1.0)
    else:  # 'prob'
        sampled_occ = torch.sigmoid(sampled_logit)
        target = torch.tanh(sharpness * (0.5 - sampled_occ))            # [B, n]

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


def sdf_occ_l2_consistency(model, latent, occ_out, resolution=64,
                            n_samples=4096, sdf_clamp=None,
                            boundary_bias_floor=0.01, detach_sdf=False):
    """Plain L2 between SDF decoder and Occ decoder at sampled voxel centres.

    Assumes the occ decoder was trained with `occ_loss_type` in `{sdf_l1, sdf_l2}`,
    so its channel *is* a signed-distance prediction rather than a logit. We
    therefore compare the two predictions directly:

        loss = mean( (sdf_decoder(latent, p) - occ_out(p))² )

    Sampling is boundary-biased using the occ decoder's own distance field:
    weight ∝ 1 / (|occ_out| + band). This focuses learning where the surface
    is, mirroring the margin variant, but without any hinge / tanh logic.

    Args:
        latent:      [B, latent_dim]
        occ_out:     [B, 1, R, R, R] — raw occ decoder output (interpreted as SDF)
        resolution:  ignored (kept for API symmetry with other cons fns)
        n_samples:   voxel centres sampled per batch item
        sdf_clamp:   if set, both predictions clamped to [-c, c] before L2
        detach_sdf:  stop gradient through sdf_pred (encoder gradient still
                     flows via occ path; see CLAUDE.md design notes)
    Returns:
        loss:      scalar
        abs_mean:  mean |sdf_pred| at sampled voxels (for monitoring)
    """
    B = latent.shape[0]
    device = latent.device
    R = occ_out.shape[-1]

    # Match preprocess_shapenet.py — corner grid linspace(-1, 1, R). The occ
    # decoder was trained so voxel (i,j,k) corresponds to this world point.
    coords = torch.linspace(-1.0, 1.0, R, device=device)
    xx, yy, zz = torch.meshgrid(coords, coords, coords, indexing='ij')
    voxel_centers = torch.stack([xx, yy, zz], dim=-1).reshape(-1, 3)   # [R³, 3]

    occ_flat = occ_out.squeeze(1).reshape(B, -1)                       # [B, R³]

    # Boundary-bias by the occ field's own distance: near-surface voxels weighted higher
    sample_w = (1.0 / (occ_flat.detach().abs() + boundary_bias_floor))
    idx = torch.multinomial(sample_w, n_samples, replacement=True)     # [B, n]

    sampled_pts = voxel_centers[idx]                                    # [B, n, 3]
    occ_at = torch.gather(occ_flat, 1, idx)                             # [B, n] — carries grad

    sdf_decoder = model.module.sdf_decoder if hasattr(model, 'module') else model.sdf_decoder
    sdf_pred = sdf_decoder(latent, sampled_pts)                         # [B, n]
    if detach_sdf:
        sdf_pred = sdf_pred.detach()

    if sdf_clamp is not None:
        sdf_pred = sdf_pred.clamp(-sdf_clamp, sdf_clamp)
        occ_at   = occ_at.clamp(-sdf_clamp, sdf_clamp)

    loss = (sdf_pred - occ_at).pow(2).mean()
    return loss, sdf_pred.detach().abs().mean()


def sdf_occ_pairwise_monotonic_consistency(
        model, latent, occ_logits, sdf_grid_gt=None,
        use_gt_sdf=True, n_pairs=4096, margin=0.0,
        drop_eps_ds=1e-3, frac_inside=0.5, block_size=8192,
        detach_sdf=True, softsign_sharpness=0.0,
        target_space='logit'):
    """Pairwise rank-monotonicity hinge between occ logit and SDF.

    For two voxel centres on the same side of the surface, the SDF ordering
    must agree with the (negated) occ-logit ordering: deeper inside ⇒ S smaller
    (more negative) ⇒ ℓ larger. Symmetric for outside. With Δs = s_b − s_a and
    Δℓ = ℓ_b − ℓ_a, consistent ⇔ Δs · Δℓ ≤ 0; loss is

        loss = mean( ReLU( sign(Δs) * Δℓ + margin ) )

    over `n_pairs` same-side pairs per shape (split frac_inside / 1−frac_inside
    between inside-only and outside-only pairs). Tie pairs (|Δs| ≤ drop_eps_ds)
    are masked out.

    Source of S
    -----------
    `use_gt_sdf=True`  → sdf_grid_gt: [B, R, R, R] used directly (preferred when
                        GT is available; cleanest signal).
    `use_gt_sdf=False` → predicted SDF from sdf_decoder at voxel centres.
                        With `detach_sdf=True` (default), SDF is a frozen
                        teacher and only occ receives gradient — same gradient
                        topology as the GT path, just with predicted ranking
                        targets. With `detach_sdf=False` AND
                        `softsign_sharpness>0`, gradient flows back to SDF too
                        via `tanh(k·ds)` (a differentiable sign surrogate);
                        with hard `sign(ds)`, ds-gradient is identically zero
                        and the detach is irrelevant.

    Returns
    -------
    loss:    scalar (or None if no valid pairs in the batch)
    abs_dl:  mean |Δℓ| over valid pairs (for monitoring; detached)
    """
    B = latent.shape[0]
    device = latent.device
    R = occ_logits.shape[-1]
    N = R ** 3

    # In logit-space, |Δℓ| is unbounded and grows with BCE-driven logit
    # confidence (std ≈ 2 at ep100), which makes the hinge gradient O(10×)
    # bigger than BCE itself at activation. Probability-space (Δp = σ(ℓ_b) −
    # σ(ℓ_a)) is naturally bounded in [-1, 1] and gives a scale-invariant
    # ranking signal. See `notes/sdf_occ_monotonic_grad_probe.md`.
    if target_space == 'prob':
        occ_score_flat = torch.sigmoid(occ_logits.squeeze(1).reshape(B, -1))
    elif target_space == 'logit':
        occ_score_flat = occ_logits.squeeze(1).reshape(B, -1)
    else:
        raise ValueError(f"target_space must be 'logit' or 'prob', got {target_space!r}")
    occ_logit_flat = occ_score_flat                              # [B, N]

    # ── 1) Build a *detached* full-grid SDF for side classification. ─────────
    # The side mask is always detached anyway, so for the predicted-SDF case
    # we run the decoder under no_grad regardless of detach_sdf. The grad path
    # (when detach_sdf=False) is reattached in step 3 below by re-querying
    # only the sampled pair coordinates — which is mathematically identical
    # to running the full grid with grad and then gathering, but uses ~32×
    # less SDF-decoder activation memory (8k pair points vs 262k grid points).
    sdf_decoder = model.module.sdf_decoder if hasattr(model, 'module') else model.sdf_decoder
    if use_gt_sdf:
        if sdf_grid_gt is None or sdf_grid_gt.numel() == 0:
            zero = torch.zeros((), device=device)
            return zero, zero
        sdf_full_detached = sdf_grid_gt.reshape(B, -1).detach()   # [B, N]
        voxel_centers = None  # not needed
    else:
        coords = torch.linspace(-1.0, 1.0, R, device=device)
        xx, yy, zz = torch.meshgrid(coords, coords, coords, indexing='ij')
        voxel_centers = torch.stack([xx, yy, zz], dim=-1).reshape(-1, 3)  # [N, 3]
        pts = voxel_centers.unsqueeze(0).expand(B, -1, -1)
        chunks = []
        with torch.no_grad():
            for i in range(0, N, block_size):
                chunks.append(sdf_decoder(latent, pts[:, i:i + block_size]))
        sdf_full_detached = torch.cat(chunks, dim=1).detach()    # [B, N]

    # ── 2) Side-classification mask (always detached). ───────────────────────
    inside_mask  = (sdf_full_detached < 0).float()
    outside_mask = 1.0 - inside_mask

    n_in_half  = int(round(n_pairs * frac_inside))
    n_out_half = n_pairs - n_in_half

    # Whether we need to reattach SDF gradient by re-querying the decoder.
    needs_sdf_grad = (not use_gt_sdf) and (not detach_sdf)

    pieces, abs_dl_pieces = [], []
    valid_total = torch.zeros((), device=device)

    for mask, n in [(inside_mask, n_in_half), (outside_mask, n_out_half)]:
        if n <= 0:
            continue
        # Per-shape validity: need ≥ 2 voxels on this side. Patch zero-mass rows
        # to uniform and gate them out via valid_shape so multinomial doesn't error.
        row_count   = mask.sum(dim=1)
        bad_rows    = row_count < 2
        w           = mask.clone()
        if bad_rows.any():
            w[bad_rows] = 1.0
        idx_a = torch.multinomial(w, n, replacement=True)        # [B, n]
        idx_b = torch.multinomial(w, n, replacement=True)
        valid_shape = (~bad_rows).unsqueeze(1).expand(-1, n)

        # ── 3) Get s_a, s_b. Either gather from detached grid (no-grad path)
        # or re-query the SDF decoder on just the sampled coords with grad. ─
        if needs_sdf_grad:
            # Gather coords for the 2n sampled voxels and re-run SDF with grad.
            # voxel_centers: [N, 3]; idx_a/idx_b: [B, n] → [B, n, 3]
            coords_a = voxel_centers[idx_a.reshape(-1)].reshape(B, n, 3)
            coords_b = voxel_centers[idx_b.reshape(-1)].reshape(B, n, 3)
            s_a = sdf_decoder(latent, coords_a)                  # [B, n], grad on
            s_b = sdf_decoder(latent, coords_b)
        else:
            s_a = sdf_full_detached.gather(1, idx_a)
            s_b = sdf_full_detached.gather(1, idx_b)
        l_a = occ_logit_flat.gather(1, idx_a)
        l_b = occ_logit_flat.gather(1, idx_b)

        ds = s_b - s_a                                            # may carry SDF grad
        dl = l_b - l_a                                            # carries occ-logit grad
        valid_tie = ds.detach().abs() > drop_eps_ds
        valid     = valid_shape & valid_tie

        if softsign_sharpness > 0:
            # Differentiable surrogate for sign(ds): tanh(k·ds). With k=10 and
            # |ds| > 0.1 the surrogate is within 1% of hard sign, but it carries
            # gradient w.r.t. ds — required when detach_sdf=False to actually
            # train the SDF head through this loss.
            sign_ds = torch.tanh(softsign_sharpness * ds)
        else:
            sign_ds = torch.sign(ds.detach())
        raw     = F.relu(sign_ds * dl + margin) * valid.float()
        pieces.append(raw.sum())
        abs_dl_pieces.append((dl.detach().abs() * valid.float()).sum())
        valid_total = valid_total + valid.float().sum()

    if valid_total.item() <= 0:
        zero = torch.zeros((), device=device)
        return zero, zero
    denom = valid_total.clamp_min(1.0)
    loss   = sum(pieces) / denom
    abs_dl = sum(abs_dl_pieces) / denom
    return loss, abs_dl


def cross_decoder_consistency(model, latent, pc_pred, lambda_normal,
                              n_subsample=1024, bidirectional=False):
    """Cross-decoder consistency: SDF=0 at PC-predicted points (+ normal align).

    Queries the SDF decoder at the PC decoder's predicted positions and asks
    SDF(p)≈0. When pc_pred carries normals (last dim ≥ 6), additionally aligns
    the SDF gradient direction with the predicted surfel normals.

    Loss = f(p)² + λ * ||n_pred - ∇f/||∇f||||²       (with normals)
    Loss = f(p)²                                       (xyz-only PC head)

    Args:
        model:     model (or model.module for DDP) — needs .sdf_decoder
        latent:    encoder output (PointNet: [B,D]; VecSet: [B,M,D])
        pc_pred:   [B, N, 3] (xyz only) or [B, N, 6] (xyz + normals)
        lambda_normal: weight for normal alignment term (ignored if no normals)
        n_subsample: subsample predicted points for memory efficiency
        bidirectional: if True, gradients flow to both SDF and PC decoders;
                       if False (default), only the SDF decoder is trained
    """
    has_normals = pc_pred.shape[-1] >= 6
    pred_xyz = pc_pred[:, :, :3]
    pred_normals = F.normalize(pc_pred[:, :, 3:6], dim=-1) if has_normals else None

    # Subsample for memory
    if pred_xyz.shape[1] > n_subsample:
        idx = torch.randperm(pred_xyz.shape[1], device=pred_xyz.device)[:n_subsample]
        pred_xyz     = pred_xyz[:, idx]
        if has_normals:
            pred_normals = pred_normals[:, idx]

    # Query SDF decoder at predicted positions. Leaf tensor needed for grad.
    query_pts = pred_xyz.detach().clone().requires_grad_(has_normals)

    sdf_decoder = model.module.sdf_decoder if hasattr(model, 'module') else model.sdf_decoder
    lat = latent if bidirectional else latent.detach()
    sdf_at_pred = sdf_decoder(lat, query_pts)   # [B, n_subsample]

    if has_normals:
        # Normal alignment via SDF gradient
        grad = points_gradient(query_pts, sdf_at_pred)
        grad_unit = grad / (grad.norm(dim=-1, keepdim=True) + 1e-8)
        normals = pred_normals if bidirectional else pred_normals.detach()
        norm_align = (normals - grad_unit).pow(2).sum(dim=-1).mean()
        loss = sdf_at_pred.pow(2).mean() + lambda_normal * norm_align
    else:
        # xyz-only PC head: just enforce SDF=0 at predicted points
        norm_align = torch.zeros((), device=sdf_at_pred.device, dtype=sdf_at_pred.dtype)
        loss = sdf_at_pred.pow(2).mean()

    return loss, norm_align


def build_manifold_latents(latent, interp_enabled=True, noise_enabled=True,
                           noise_std=0.1, noise_std_mode='fraction',
                           interp_multiplier=1):
    """Synthesize on-manifold latents from a batch of real encoder latents via
    interpolation and/or additive noise. Used as a fallback when no flow model
    is provided.

    `interp_multiplier` controls how many independent [B, D] interpolation
    tensors are produced (1x = B synthetic latents, 2x = 2B, 4x = 4B), each a
    fresh random pairwise interpolation. The consistency loss averages over the
    returned list, so a larger multiplier increases interpolated-latent coverage
    per step at the same loss weight.

    Returns a list of [B, D] tensors. Gradients flow back to the encoder.
    """
    out = []
    B, D = latent.shape
    if interp_enabled and B > 1:
        for _ in range(max(1, int(interp_multiplier))):
            idx = torch.randperm(B, device=latent.device)
            alpha = torch.rand(B, 1, device=latent.device, dtype=latent.dtype)
            out.append(alpha * latent + (1.0 - alpha) * latent[idx])
    if noise_enabled:
        if noise_std_mode == 'fraction':
            scale = noise_std * latent.detach().std(dim=0, keepdim=True)  # [1, D]
        else:
            scale = noise_std
        out.append(latent + torch.randn_like(latent) * scale)
    return out


def load_flow_sampler(ckpt_path: str, device: torch.device, n_steps: int = 10):
    """Load a trained RectifiedFlow checkpoint and return a sampling callable.

    The returned function samples B latents from the flow model in n_steps
    Euler steps. The latents are detached from the autograd graph — manifold
    consistency applied to them trains only the decoders, not the encoder.

    Args:
        ckpt_path: path to flow checkpoint saved by train_flow.py
        device: target device
        n_steps: Euler integration steps (10 is fast; 50+ for higher quality)
    Returns:
        sample_fn: (B: int) -> Tensor[B, D]  (on `device`, no grad)
    """
    from models.rectified_flow import RectifiedFlow
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    cfg = ckpt['cfg']
    latent_dim = cfg['model']['latent_dim']
    flow_cfg = cfg['flow']
    model = RectifiedFlow(
        latent_dim=latent_dim,
        hidden_dim=flow_cfg['hidden_dim'],
        n_layers=flow_cfg['n_layers'],
        time_dim=flow_cfg['time_dim'],
        dropout=0.0,
        logit_normal=flow_cfg.get('logit_normal', True),
    ).to(device)
    model.load_state_dict(ckpt['model'])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    print(f"Loaded flow sampler from {ckpt_path} (ep {ckpt.get('epoch', '?')}, {n_steps} steps)")

    def sample_fn(B: int) -> torch.Tensor:
        with torch.no_grad():
            return model.sample(B, n_steps, device)

    return sample_fn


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
                    log_writer=None, args=None, flow_sampler=None):
    model.train(True)
    metric_logger = misc.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', misc.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    header = 'Epoch: [{}]'.format(epoch)
    print_freq = 20

    accum_iter       = args.train.accum_iter
    active           = set(args.decoder.active)
    lambda_near      = args.decoder.lambda_near
    n_vol            = args.decoder.n_vol
    lambda_pc        = args.decoder.lambda_pc
    lambda_normal_pc = args.decoder.lambda_normal_pc
    use_eikonal      = args.decoder.use_eikonal
    # Eikonal ramp: linearly increase lambda_eikonal from 0 → target over eikonal_ramp_epochs
    _lambda_eikonal_target = args.decoder.lambda_eikonal
    _eikonal_ramp = getattr(args.decoder, 'eikonal_ramp_epochs', 0)
    if use_eikonal and _eikonal_ramp > 0:
        lambda_eikonal = min(_lambda_eikonal_target,
                             _lambda_eikonal_target * epoch / _eikonal_ramp)
    else:
        lambda_eikonal = _lambda_eikonal_target
    sdf_clamp        = args.decoder.sdf_clamp
    use_consistency  = args.decoder.use_consistency
    use_occ          = getattr(args.decoder, 'voxel_resolution', 0) > 0
    lambda_occ       = getattr(args.decoder, 'lambda_occ', 1.0)
    # occ_loss_type: 'bce' (binary occ_grid, default), 'sdf_l1', or 'sdf_l2' (dense mesh SDF).
    # sdf_l{1,2} reinterprets the occ decoder's channel as a per-voxel signed distance
    # supervised by the mesh-accurate sdf_grid. L1 matches DeepSDF; L2 is legacy.
    occ_loss_type    = getattr(args.decoder, 'occ_loss_type', 'bce')
    occ_is_sdf       = occ_loss_type in ('sdf_l1', 'sdf_l2')
    occ_sdf_clamp    = getattr(args.decoder, 'occ_sdf_clamp', sdf_clamp)
    occ_pos_weight   = getattr(args.decoder, 'occ_pos_weight', None)
    if use_occ and occ_loss_type == 'bce':
        pw = (torch.tensor([float(occ_pos_weight)], device=device)
              if occ_pos_weight is not None else None)
        occ_criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pw)
    else:
        occ_criterion = None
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
    sdf_occ_deadzone_target_space = getattr(args.decoder, 'sdf_occ_deadzone_target_space', 'logit')
    sdf_occ_deadzone_logit_scale  = getattr(args.decoder, 'sdf_occ_deadzone_logit_scale', 5.0)
    # Chamfer-type specific
    sdf_occ_chamfer_cell_mult = getattr(args.decoder, 'sdf_occ_chamfer_cell_mult', 0.0)
    # L2-type consistency (requires occ_loss_type in {sdf_l1, sdf_l2})
    sdf_occ_l2_n_samples  = getattr(args.decoder, 'sdf_occ_l2_n_samples', 4096)
    sdf_occ_l2_clamp      = getattr(args.decoder, 'sdf_occ_l2_clamp', occ_sdf_clamp)
    sdf_occ_l2_detach_sdf = getattr(args.decoder, 'sdf_occ_l2_detach_sdf', False)
    # Latent decorrelation / variance regularization (VICReg-style).
    # Pushes the encoder to spread mass across more coordinates so effective
    # rank doesn't collapse under joint pressure (see notes/latent_spectrum.md).
    latent_var_w   = getattr(args.decoder, 'latent_var_loss_weight', 0.0)
    latent_var_tgt = getattr(args.decoder, 'latent_var_target', 1.0)
    latent_cov_w   = getattr(args.decoder, 'latent_cov_loss_weight', 0.0)
    # Pairwise-monotonic-type consistency (rank hinge between occ logit and SDF)
    sdf_occ_pairwise_use_gt_sdf  = getattr(args.decoder, 'sdf_occ_pairwise_use_gt_sdf', True)
    sdf_occ_pairwise_n_pairs     = getattr(args.decoder, 'sdf_occ_pairwise_n_pairs', 4096)
    sdf_occ_pairwise_margin      = getattr(args.decoder, 'sdf_occ_pairwise_margin', 0.0)
    sdf_occ_pairwise_drop_eps_ds = getattr(args.decoder, 'sdf_occ_pairwise_drop_eps_ds', 1e-3)
    sdf_occ_pairwise_frac_inside = getattr(args.decoder, 'sdf_occ_pairwise_frac_inside', 0.5)
    sdf_occ_pairwise_detach_sdf  = getattr(args.decoder, 'sdf_occ_pairwise_detach_sdf', True)
    sdf_occ_pairwise_softsign_sharpness = getattr(args.decoder, 'sdf_occ_pairwise_softsign_sharpness', 0.0)
    sdf_occ_pairwise_target_space = getattr(args.decoder, 'sdf_occ_pairwise_target_space', 'logit')
    use_sdf_occ_cons = (use_occ and 'sdf' in active and 'occ' in active
                        and sdf_occ_cons_start <= epoch < sdf_occ_cons_end)
    # ConvONet tri-plane head (parallel branch). Flag is on cfg.decoder.convonet.enabled.
    cn_cfg = getattr(args.decoder, 'convonet', None)
    use_convonet = bool(cn_cfg is not None and getattr(cn_cfg, 'enabled', False))
    lambda_convonet_occ = float(getattr(cn_cfg, 'lambda_occ', 1.0)) if use_convonet else 0.0
    if use_convonet:
        active.add('convonet')
        if use_sdf_occ_cons:
            raise ValueError(
                "use_convonet=True is incompatible with sdf_occ_consistency "
                "for now — the consistency machinery operates on the DCGAN "
                "occ decoder, not the ConvONet head. Disable one or the other.")
    convonet_criterion = torch.nn.BCEWithLogitsLoss() if use_convonet else None
    alpha = None
    if use_sdf_occ_cons and sdf_occ_cons_type == 'chamfer':
        epochs_since = epoch - sdf_occ_cons_start
        alpha = (alpha_start + (alpha_end - alpha_start) * (epochs_since / alpha_anneal_epochs)
                 if epochs_since < alpha_anneal_epochs else alpha_end)
    use_normals      = args.model.use_normals
    bidirectional_consistency = getattr(args.decoder, 'bidirectional_consistency', False)
    lambda_consistency = getattr(args.decoder, 'lambda_consistency', 1.0)
    # Manifold consistency (1a): apply the same cons losses to synthetic latents
    # built from interpolation and/or z+noise. Activates at consistency_start_epoch.
    use_manifold_cons        = getattr(args.decoder, 'use_manifold_consistency', False)
    manifold_cons_weight     = getattr(args.decoder, 'manifold_consistency_weight', 1.0)
    # Manifold-side SDF↔Occ weight. Defaults to the train-shape weight to keep
    # legacy configs unchanged. Override when running manifold-only ablations
    # where train-shape weight is set to 0 but manifold-side should stay active.
    manifold_sdf_occ_weight  = getattr(args.decoder, 'manifold_sdf_occ_weight', None)
    if manifold_sdf_occ_weight is None:
        manifold_sdf_occ_weight = sdf_occ_cons_weight
    manifold_interp_enabled  = getattr(args.decoder, 'manifold_interp_enabled', True)
    manifold_interp_multiplier = getattr(args.decoder, 'manifold_interp_multiplier', 1)
    manifold_noise_enabled   = getattr(args.decoder, 'manifold_noise_enabled', True)
    manifold_noise_std       = getattr(args.decoder, 'manifold_noise_std', 0.1)
    manifold_noise_std_mode  = getattr(args.decoder, 'manifold_noise_std_mode', 'fraction')
    if use_manifold_cons and epoch < consistency_start_epoch:
        use_manifold_cons = False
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

    for data_iter_step, (points, labels, surface, gt_pc, surface_normals, gt_normals, _, _, occ_gt_grid, sdf_gt_grid,
                          convonet_inputs, convonet_queries, convonet_labels) in enumerate(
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
            if (occ_is_sdf or sdf_occ_cons_type == 'l2'
                or (sdf_occ_cons_type == 'monotonic' and sdf_occ_pairwise_use_gt_sdf)
                ) and sdf_gt_grid.numel() > 0:
                sdf_gt_grid = sdf_gt_grid.to(device, non_blocking=True)
        if use_convonet:
            convonet_inputs  = convonet_inputs.to(device, non_blocking=True)
            convonet_queries = convonet_queries.to(device, non_blocking=True)
            convonet_labels  = convonet_labels.to(device, non_blocking=True)

        # Build encoder input: xyz only, or xyz+normals (surfels)
        surface_enc = torch.cat([surface, surface_normals], dim=-1) if use_normals else surface

        cn_kwargs = (dict(convonet_inputs=convonet_inputs,
                          convonet_queries=convonet_queries)
                     if use_convonet else {})

        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=False):

            if 'sdf' in active:
                if use_eikonal:
                    points = points.requires_grad_(True)
                points_all, surface_for_norm = _build_sdf_inputs(
                    points, surface, use_eikonal, use_consistency, use_normals)
                outputs    = model(surface_enc, points_all, active=active, **cn_kwargs)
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
                outputs = model(surface_enc, queries=None, active=active, **cn_kwargs)
                sdf_losses = {}

            if 'pc' in active:
                pc_pred = outputs['pc']
                pc_cd_heads, pc_nl_heads = [], []
                loss_chamfer_concat = None
                if 'pc_heads' in outputs:
                    loss_chamfer, loss_normal_pc, pc_cd_heads, pc_nl_heads = multihead_pc_loss(
                        outputs['pc_heads'], gt_pc, gt_normals, use_normals)
                    loss_pc = loss_chamfer
                    if loss_normal_pc is not None:
                        loss_pc = loss_pc + lambda_normal_pc * loss_normal_pc
                    # Metric only: concat cloud vs GT, comparable to single-head runs.
                    with torch.no_grad():
                        loss_chamfer_concat = chamfer_loss(pc_pred[:, :, :3], gt_pc)
                elif use_normals:
                    pc_normals = F.normalize(pc_pred[:, :, 3:], dim=-1)
                    loss_chamfer, loss_normal_pc = surfel_loss(
                        pc_pred[:, :, :3], pc_normals,
                        gt_pc, gt_normals)
                    loss_pc = loss_chamfer + lambda_normal_pc * loss_normal_pc
                else:
                    loss_chamfer = chamfer_loss(pc_pred[:, :, :3], gt_pc)
                    loss_normal_pc = None
                    loss_pc = loss_chamfer

            loss_convonet = None
            convonet_iou  = None
            if use_convonet and 'convonet_logits' in outputs:
                cn_logits = outputs['convonet_logits']     # [B, Q]
                loss_convonet = convonet_criterion(cn_logits, convonet_labels)
                with torch.no_grad():
                    pred_cn = cn_logits > 0
                    gt_cn   = convonet_labels > 0.5
                    inter = (pred_cn & gt_cn).float().sum(dim=1)
                    union = (pred_cn | gt_cn).float().sum(dim=1)
                    convonet_iou = (inter / union.clamp(min=1)).mean().item()

            loss_occ = None
            if 'occ' in active and use_occ and 'occ' in outputs:
                occ_out = outputs['occ']             # [B, 1, R, R, R]
                if occ_is_sdf:
                    sdf_target = sdf_gt_grid.unsqueeze(1)   # [B, 1, R, R, R]
                    pred = occ_out
                    tgt  = sdf_target
                    if occ_sdf_clamp is not None:
                        pred = pred.clamp(-occ_sdf_clamp, occ_sdf_clamp)
                        tgt  = tgt.clamp(-occ_sdf_clamp, occ_sdf_clamp)
                    diff = pred - tgt
                    loss_occ = diff.abs().mean() if occ_loss_type == 'sdf_l1' else diff.pow(2).mean()
                else:  # 'bce'
                    occ_target = occ_gt_grid.unsqueeze(1)   # [B, 1, R, R, R]
                    loss_occ = occ_criterion(occ_out, occ_target)

            # Cross-decoder consistency: use predicted surfel normals
            # instead of GT normals to align SDF gradients with PC decoder
            cross_consistency_loss = None
            if use_consistency and 'pc' in active and 'sdf' in active:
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
                        target_space=sdf_occ_deadzone_target_space,
                        logit_scale=sdf_occ_deadzone_logit_scale,
                    )
                elif sdf_occ_cons_type == 'l2':
                    sdf_occ_cons_loss, sdf_occ_pseudo_mean = sdf_occ_l2_consistency(
                        model, outputs['latent'], occ_log,
                        resolution=getattr(args.decoder, 'voxel_resolution', 64),
                        n_samples=sdf_occ_l2_n_samples,
                        sdf_clamp=sdf_occ_l2_clamp,
                        detach_sdf=sdf_occ_l2_detach_sdf,
                    )
                elif sdf_occ_cons_type == 'monotonic':
                    sdf_occ_cons_loss, sdf_occ_pseudo_mean = sdf_occ_pairwise_monotonic_consistency(
                        model, outputs['latent'], occ_log,
                        sdf_grid_gt=(sdf_gt_grid if sdf_occ_pairwise_use_gt_sdf else None),
                        use_gt_sdf=sdf_occ_pairwise_use_gt_sdf,
                        n_pairs=sdf_occ_pairwise_n_pairs,
                        margin=sdf_occ_pairwise_margin,
                        drop_eps_ds=sdf_occ_pairwise_drop_eps_ds,
                        frac_inside=sdf_occ_pairwise_frac_inside,
                        detach_sdf=sdf_occ_pairwise_detach_sdf,
                        softsign_sharpness=sdf_occ_pairwise_softsign_sharpness,
                        target_space=sdf_occ_pairwise_target_space,
                    )
                else:  # 'chamfer' (default)
                    _R = getattr(args.decoder, 'voxel_resolution', 64)
                    sdf_occ_cons_loss, sdf_occ_pseudo_mean = sdf_occ_consistency(
                        model, outputs['latent'], occ_log, alpha,
                        resolution=_R,
                        lambda_normal=lambda_normal,
                        dead_zone=sdf_occ_chamfer_cell_mult * (2.0 / _R),
                    )

            # Manifold-latent consistency: run the SAME active cons losses on
            # synthetic latents built from interpolation + z+noise. No GT is
            # needed because cross-cons and sdf-occ cons are self-consistency.
            manifold_cross_loss = None
            manifold_sdf_occ_loss = None
            if use_manifold_cons and 'latent' in outputs:
                real_latent = outputs['latent']
                if flow_sampler is not None:
                    # Sample on-manifold latents from the frozen flow model.
                    # These have no encoder gradient — loss trains decoders only.
                    z_list = [flow_sampler(real_latent.shape[0])]
                else:
                    z_list = build_manifold_latents(
                        real_latent,
                        interp_enabled=manifold_interp_enabled,
                        noise_enabled=manifold_noise_enabled,
                        noise_std=manifold_noise_std,
                        noise_std_mode=manifold_noise_std_mode,
                        interp_multiplier=manifold_interp_multiplier,
                    )
                _pc_dec  = (model.module.pc_decoder  if hasattr(model, 'module') else model.pc_decoder)
                _occ_dec = (model.module.occ_decoder if hasattr(model, 'module') else model.occ_decoder)
                # Manifold-cons runs on its own schedule, independent of whether
                # the train-shape cons losses fired this step. Gate on decoder
                # availability + active-set + epoch schedule, not on the
                # train-shape loss objects (which are None when use_consistency
                # / use_sdf_occ_cons are off but manifold-cons is still wanted).
                do_cross   = ('pc' in active and 'sdf' in active) and (_pc_dec is not None)
                do_sdf_occ = (use_occ and 'sdf' in active and 'occ' in active
                              and 'occ' in outputs
                              and sdf_occ_cons_start <= epoch < sdf_occ_cons_end
                              and _occ_dec is not None)
                for z_syn in z_list:
                    if do_cross:
                        pc_syn = _pc_dec(z_syn)
                        mc, _ = cross_decoder_consistency(
                            model, z_syn, pc_syn,
                            lambda_normal=lambda_normal,
                            bidirectional=bidirectional_consistency,
                        )
                        manifold_cross_loss = mc if manifold_cross_loss is None else manifold_cross_loss + mc
                    if do_sdf_occ:
                        occ_syn = _occ_dec(z_syn)
                        if sdf_occ_cons_type == 'margin':
                            ms, _ = sdf_occ_margin_consistency(
                                model, z_syn, occ_syn,
                                margin=sdf_occ_margin,
                                n_samples=sdf_occ_margin_n_samples,
                                sharpness=sdf_occ_margin_sharpness,
                                detach_sdf=sdf_occ_margin_detach_sdf,
                            )
                        elif sdf_occ_cons_type == 'deadzone':
                            ms, _ = sdf_occ_deadzone_consistency(
                                model, z_syn, occ_syn,
                                n_samples=sdf_occ_deadzone_n_samples,
                                sharpness=sdf_occ_deadzone_sharpness,
                                cell_mult=sdf_occ_deadzone_cell_mult,
                                margin_mult=sdf_occ_deadzone_margin_mult,
                                detach_sdf=sdf_occ_deadzone_detach_sdf,
                                target_space=sdf_occ_deadzone_target_space,
                                logit_scale=sdf_occ_deadzone_logit_scale,
                            )
                        elif sdf_occ_cons_type == 'l2':
                            ms, _ = sdf_occ_l2_consistency(
                                model, z_syn, occ_syn,
                                resolution=getattr(args.decoder, 'voxel_resolution', 64),
                                n_samples=sdf_occ_l2_n_samples,
                                sdf_clamp=sdf_occ_l2_clamp,
                                detach_sdf=sdf_occ_l2_detach_sdf,
                            )
                        elif sdf_occ_cons_type == 'monotonic':
                            # Manifold has no GT SDF; force predicted-SDF source.
                            ms, _ = sdf_occ_pairwise_monotonic_consistency(
                                model, z_syn, occ_syn,
                                sdf_grid_gt=None,
                                use_gt_sdf=False,
                                n_pairs=sdf_occ_pairwise_n_pairs,
                                margin=sdf_occ_pairwise_margin,
                                drop_eps_ds=sdf_occ_pairwise_drop_eps_ds,
                                frac_inside=sdf_occ_pairwise_frac_inside,
                                detach_sdf=sdf_occ_pairwise_detach_sdf,
                                softsign_sharpness=sdf_occ_pairwise_softsign_sharpness,
                                target_space=sdf_occ_pairwise_target_space,
                            )
                        else:  # 'chamfer'
                            _R = getattr(args.decoder, 'voxel_resolution', 64)
                            ms, _ = sdf_occ_consistency(
                                model, z_syn, occ_syn, alpha,
                                resolution=_R,
                                lambda_normal=lambda_normal,
                                dead_zone=sdf_occ_chamfer_cell_mult * (2.0 / _R),
                            )
                        manifold_sdf_occ_loss = ms if manifold_sdf_occ_loss is None else manifold_sdf_occ_loss + ms
                n_syn = max(len(z_list), 1)
                if manifold_cross_loss   is not None: manifold_cross_loss   = manifold_cross_loss   / n_syn
                if manifold_sdf_occ_loss is not None: manifold_sdf_occ_loss = manifold_sdf_occ_loss / n_syn

            # Assemble total loss from active decoders
            loss = None
            if 'sdf' in active:
                loss = sdf_losses['sdf']
            if 'pc' in active:
                loss = loss_pc if loss is None else loss + lambda_pc * loss_pc
            if loss_occ is not None:
                loss = lambda_occ * loss_occ if loss is None else loss + lambda_occ * loss_occ
            if loss_convonet is not None:
                loss = (lambda_convonet_occ * loss_convonet if loss is None
                        else loss + lambda_convonet_occ * loss_convonet)
            if cross_consistency_loss is not None:
                loss = loss + lambda_consistency * cross_consistency_loss
            if sdf_occ_cons_loss is not None:
                loss = loss + sdf_occ_cons_weight * sdf_occ_cons_loss
            if manifold_cross_loss is not None:
                loss = loss + manifold_cons_weight * lambda_consistency * manifold_cross_loss
            if manifold_sdf_occ_loss is not None:
                loss = loss + manifold_cons_weight * manifold_sdf_occ_weight * manifold_sdf_occ_loss

            # Latent variance / decorrelation regularizer. Acts directly on
            # the encoder output. Variance term pushes per-coord std up to
            # target; covariance term penalises off-diagonal Cov(Z).
            loss_latent_var = None
            loss_latent_cov = None
            if (latent_var_w > 0 or latent_cov_w > 0) and 'latent' in outputs:
                z = outputs['latent']
                if z.ndim == 3:
                    z = z.flatten(0, 1)  # vecset [B, M, D] → [B*M, D]
                z_c = z - z.mean(dim=0, keepdim=True)
                if latent_var_w > 0:
                    std = torch.sqrt(z_c.var(dim=0, unbiased=False) + 1e-4)
                    loss_latent_var = F.relu(latent_var_tgt - std).mean()
                    loss = loss + latent_var_w * loss_latent_var
                if latent_cov_w > 0:
                    B_, D_ = z_c.shape
                    cov = (z_c.transpose(0, 1) @ z_c) / max(1, B_ - 1)
                    off = cov - torch.diag(torch.diag(cov))
                    loss_latent_cov = off.pow(2).sum() / D_
                    loss = loss + latent_cov_w * loss_latent_cov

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
            if manifold_cross_loss is not None:
                grad_norms['manifold_cross_cons'] = _latent_grad_norm(
                    manifold_cons_weight * lambda_consistency * manifold_cross_loss, latent)
            if manifold_sdf_occ_loss is not None:
                grad_norms['manifold_sdf_occ_cons'] = _latent_grad_norm(
                    manifold_cons_weight * manifold_sdf_occ_weight * manifold_sdf_occ_loss, latent)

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
            if pc_cd_heads:
                metric_logger.update(**{f'loss_chamfer_h{i}': cd.item()
                                        for i, cd in enumerate(pc_cd_heads)})
                metric_logger.update(**{f'loss_normal_pc_h{i}': nl.item()
                                        for i, nl in enumerate(pc_nl_heads)})
            if loss_chamfer_concat is not None:
                metric_logger.update(loss_chamfer_concat=loss_chamfer_concat.item())
        if cross_consistency_loss is not None:
            metric_logger.update(loss_cross_consistency=cross_consistency_loss.item(),
                                 loss_cross_norm_align=cross_norm_align.item())
        if loss_occ is not None:
            metric_logger.update(loss_occ=loss_occ.item())
        if loss_convonet is not None:
            metric_logger.update(loss_convonet_occ=loss_convonet.item(),
                                 convonet_iou=convonet_iou)
        if sdf_occ_cons_loss is not None:
            metric_logger.update(loss_sdf_occ_cons=sdf_occ_cons_loss.item(),
                                 sdf_occ_pseudo_mean=sdf_occ_pseudo_mean.item())
            if alpha is not None:
                metric_logger.update(sdf_occ_alpha=alpha)
        if manifold_cross_loss is not None:
            metric_logger.update(loss_manifold_cross_cons=manifold_cross_loss.item())
        if manifold_sdf_occ_loss is not None:
            metric_logger.update(loss_manifold_sdf_occ_cons=manifold_sdf_occ_loss.item())
        if loss_latent_var is not None:
            metric_logger.update(loss_latent_var=loss_latent_var.item())
        if loss_latent_cov is not None:
            metric_logger.update(loss_latent_cov=loss_latent_cov.item())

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
                    log_writer.add_scalar('train/lambda_eikonal',  lambda_eikonal,                  epoch_1000x)
                if 'consistency' in sdf_losses:
                    log_writer.add_scalar('train/loss_consistency', sdf_losses['consistency'].item(), epoch_1000x)
                    log_writer.add_scalar('train/loss_norm_align',  sdf_losses['norm_align'].item(),  epoch_1000x)
            if 'pc' in active:
                log_writer.add_scalar('train/loss_chamfer', loss_chamfer.item(), epoch_1000x)
                if use_normals and loss_normal_pc is not None:
                    log_writer.add_scalar('train/loss_normal_pc', loss_normal_pc.item(), epoch_1000x)
                for i, cd in enumerate(pc_cd_heads):
                    log_writer.add_scalar(f'train/loss_chamfer_h{i}', cd.item(), epoch_1000x)
                for i, nl in enumerate(pc_nl_heads):
                    log_writer.add_scalar(f'train/loss_normal_pc_h{i}', nl.item(), epoch_1000x)
                if loss_chamfer_concat is not None:
                    log_writer.add_scalar('train/loss_chamfer_concat', loss_chamfer_concat.item(), epoch_1000x)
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
            if manifold_cross_loss is not None:
                log_writer.add_scalar('train/loss_manifold_cross_cons',
                                      manifold_cross_loss.item(), epoch_1000x)
            if manifold_sdf_occ_loss is not None:
                log_writer.add_scalar('train/loss_manifold_sdf_occ_cons',
                                      manifold_sdf_occ_loss.item(), epoch_1000x)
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
    """Validation pass — no gradient-based losses (eikonal/consistency).

    Beyond the batch-mean losses, logs three signals tuned to catch training-time
    SDF instabilities that L1-on-sampled-points misses (see notes/eval_sweep_ep500-900.md):
      - sdf_sign_err : fraction of near-surface points (|sdf_gt| < eps) where
                       SDF and GT disagree in sign. Sensitive to topology
                       defects that sampled L1 averages away.
      - loss_near_p99 / _max : per-point tail percentiles of |SDF error|.
                               A handful of pathological shapes show up here
                               even when batch means stay flat.
      - mc_n_failed / mc_cd_subset : low-res (64³) MC on a fixed handful of
                                     val shapes; counts empty meshes and mean
                                     Chamfer on extracted ones. Directly measures
                                     the thing marching cubes actually cares about.
    """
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
    occ_loss_type = getattr(args.decoder, 'occ_loss_type', 'bce')
    occ_is_sdf    = occ_loss_type in ('sdf_l1', 'sdf_l2')
    occ_sdf_clamp = getattr(args.decoder, 'occ_sdf_clamp', sdf_clamp)
    occ_criterion = (torch.nn.BCEWithLogitsLoss()
                     if use_occ and occ_loss_type == 'bce' else None)
    cn_cfg = getattr(args.decoder, 'convonet', None)
    use_convonet = bool(cn_cfg is not None and getattr(cn_cfg, 'enabled', False))
    if use_convonet:
        active.add('convonet')
    convonet_criterion = torch.nn.BCEWithLogitsLoss() if use_convonet else None

    # Sign-error band: points with min_eps < |gt_sdf| < eps are the ones MC cares about.
    # Excluding the inner |gt_sdf| < min_eps zone matters because near_points are
    # sampled with σ=0.005 around the surface — half of them have |gt_sdf| smaller
    # than typical prediction precision, making sign intrinsically a coin flip there.
    sign_err_eps     = float(getattr(args.decoder, 'sdf_sign_err_eps', 0.05))
    sign_err_min_eps = float(getattr(args.decoder, 'sdf_sign_err_min_eps', 0.005))
    # Low-res MC on a fixed subset of val shapes (opt-in).
    mc_every       = int(getattr(args.train, 'val_mc_every', 0))       # 0 disables
    mc_n_shapes    = int(getattr(args.train, 'val_mc_n_shapes', 8))
    mc_resolution  = int(getattr(args.train, 'val_mc_resolution', 64))
    mc_n_samples   = int(getattr(args.train, 'val_mc_n_samples', 2048))
    do_mc = ('sdf' in active and mc_every > 0 and mc_n_shapes > 0
             and epoch % mc_every == 0)
    mc_cache = []  # list of (latent_slice, gt_surface_np) collected lazily from the val loop

    # Per-point |SDF error| tail. Accumulated on CPU as float32 — ~2MB for 413x1024 points.
    near_err_chunks = []

    for (points, labels, surface, gt_pc, surface_normals, gt_normals, _, _, occ_gt_grid, sdf_gt_grid,
         convonet_inputs, convonet_queries, convonet_labels) in metric_logger.log_every(
            data_loader, print_freq, header):

        points          = points.to(device, non_blocking=True)
        labels          = labels.to(device, non_blocking=True)
        surface         = surface.to(device, non_blocking=True)
        gt_pc           = gt_pc.to(device, non_blocking=True)
        surface_normals = surface_normals.to(device, non_blocking=True)
        gt_normals      = gt_normals.to(device, non_blocking=True)
        if use_occ:
            occ_gt_grid = occ_gt_grid.to(device, non_blocking=True)
            if occ_is_sdf and sdf_gt_grid.numel() > 0:
                sdf_gt_grid = sdf_gt_grid.to(device, non_blocking=True)
        if use_convonet:
            convonet_inputs  = convonet_inputs.to(device, non_blocking=True)
            convonet_queries = convonet_queries.to(device, non_blocking=True)
            convonet_labels  = convonet_labels.to(device, non_blocking=True)

        surface_enc = torch.cat([surface, surface_normals], dim=-1) if use_normals else surface

        cn_kwargs = (dict(convonet_inputs=convonet_inputs,
                          convonet_queries=convonet_queries)
                     if use_convonet else {})

        # Val: points = cat(vol_points, near_points), each [B, sdf_size, 3].
        # vol_points is uniform in the volume so |sdf_gt| spans the full range —
        # exposes "all-positive" SDF collapse that near_points (|sdf_gt|≈0) miss.
        n_query = points.shape[1]
        n_vol   = n_query // 2
        if 'sdf' in active:
            points_all = torch.cat([points, surface.detach()], dim=1)
            outputs    = model(surface_enc, points_all, active=active, **cn_kwargs)
        else:
            outputs    = model(surface_enc, queries=None, active=active, **cn_kwargs)

        loss_value = 0.0

        if 'sdf' in active:
            output = outputs['o']
            out_vol,  gt_vol  = output[:, :n_vol],        labels[:, :n_vol]
            out_near, gt_near = output[:, n_vol:n_query], labels[:, n_vol:n_query]
            if sdf_clamp is not None:
                out_vol  = out_vol.clamp(-sdf_clamp, sdf_clamp)
                gt_vol   = gt_vol.clamp(-sdf_clamp, sdf_clamp)
                out_near = out_near.clamp(-sdf_clamp, sdf_clamp)
                gt_near  = gt_near.clamp(-sdf_clamp, sdf_clamp)
            loss_vol     = criterion(out_vol,  gt_vol)
            loss_near    = criterion(out_near, gt_near)
            loss_surface = output[:, n_query:].abs().mean()
            loss_value  += (10 * loss_near + loss_surface).item()
            # pred_neg_frac on vol queries: fraction of SDF queries the model
            # predicts < 0. Healthy chairs ~0.03-0.05; "all positive" SDF
            # collapse → ~0. Single scalar that catches collapses which
            # loss_vol/loss_near/sign_err all miss (they saturate or average
            # away because near-surface |gt|≈0 keeps L1 small either way).
            pred_neg_frac = (output[:, :n_query] < 0).float().mean()
            metric_logger.update(loss_vol=loss_vol.item(),
                                 loss_near=loss_near.item(),
                                 loss_surface=loss_surface.item(),
                                 pred_neg_frac=pred_neg_frac.item())

            # Tail of per-point |SDF error| on near queries. L1 mean averages
            # catastrophic shapes away; p99/max expose them.
            near_abs_err = (out_near - gt_near).abs().detach()
            near_err_chunks.append(near_abs_err.flatten().float().cpu())

            # Sign-error fraction restricted to points close to (but not on) the true surface.
            # Wrong sign here corresponds directly to MC topology defects.
            gt_near_abs = gt_near.abs()
            near_band = (gt_near_abs < sign_err_eps) & (gt_near_abs > sign_err_min_eps)
            denom = near_band.float().sum()
            if denom > 0:
                sign_mismatch = ((out_near * gt_near) < 0) & near_band
                sign_err = (sign_mismatch.float().sum() / denom).item()
                metric_logger.update(sdf_sign_err=sign_err)

        if 'pc' in active:
            pc_pred = outputs['pc']
            if 'pc_heads' in outputs:
                loss_chamfer, loss_normal_pc, pc_cd_heads, pc_nl_heads = multihead_pc_loss(
                    outputs['pc_heads'], gt_pc, gt_normals, use_normals)
                if loss_normal_pc is not None:
                    metric_logger.update(loss_normal_pc=loss_normal_pc.item())
                metric_logger.update(**{f'loss_chamfer_h{i}': cd.item()
                                        for i, cd in enumerate(pc_cd_heads)})
                metric_logger.update(**{f'loss_normal_pc_h{i}': nl.item()
                                        for i, nl in enumerate(pc_nl_heads)})
                # Concat-cloud Chamfer: the run-to-run comparable scalar.
                loss_chamfer_concat = chamfer_loss(pc_pred[:, :, :3], gt_pc)
                metric_logger.update(loss_chamfer_concat=loss_chamfer_concat.item())
            elif use_normals:
                pc_normals = F.normalize(pc_pred[:, :, 3:], dim=-1)
                loss_chamfer, loss_normal_pc = surfel_loss(
                    pc_pred[:, :, :3], pc_normals, gt_pc, gt_normals)
                metric_logger.update(loss_normal_pc=loss_normal_pc.item())
            else:
                loss_chamfer = chamfer_loss(pc_pred[:, :, :3], gt_pc)
            loss_value += lambda_pc * loss_chamfer.item()
            metric_logger.update(loss_chamfer=loss_chamfer.item())

        if 'occ' in active and use_occ and 'occ' in outputs:
            occ_out = outputs['occ']                 # [B, 1, R, R, R]
            if occ_is_sdf:
                sdf_target = sdf_gt_grid.unsqueeze(1)
                p = occ_out; t = sdf_target
                if occ_sdf_clamp is not None:
                    p = p.clamp(-occ_sdf_clamp, occ_sdf_clamp)
                    t = t.clamp(-occ_sdf_clamp, occ_sdf_clamp)
                diff = p - t
                loss_vx = (diff.abs().mean().item() if occ_loss_type == 'sdf_l1'
                           else diff.pow(2).mean().item())
                # IoU via sign: occupancy = (sdf <= 0)
                with torch.no_grad():
                    pred = (occ_out <= 0)
                    gt   = (sdf_target <= 0)
            else:  # 'bce'
                occ_target = occ_gt_grid.unsqueeze(1)
                loss_vx = occ_criterion(occ_out, occ_target).item()
                with torch.no_grad():
                    pred = (torch.sigmoid(occ_out) > 0.5)
                    gt   = occ_target > 0.5
            loss_value += lambda_occ * loss_vx
            metric_logger.update(loss_occ=loss_vx)
            with torch.no_grad():
                # Per-shape IoU: sum over spatial dims, divide, average over batch.
                spatial = tuple(range(1, pred.ndim))
                inter = (pred & gt).float().sum(spatial)   # [B]
                union = (pred | gt).float().sum(spatial)   # [B]
                iou = (inter / union.clamp(min=1)).mean().item()
            metric_logger.update(occ_iou=iou)

        if use_convonet and 'convonet_logits' in outputs:
            cn_logits = outputs['convonet_logits']
            loss_cn = convonet_criterion(cn_logits, convonet_labels).item()
            with torch.no_grad():
                pred_cn = cn_logits > 0
                gt_cn   = convonet_labels > 0.5
                inter = (pred_cn & gt_cn).float().sum(dim=1)
                union = (pred_cn | gt_cn).float().sum(dim=1)
                cn_iou = (inter / union.clamp(min=1)).mean().item()
            metric_logger.update(loss_convonet_occ=loss_cn, convonet_iou=cn_iou)

        # Stash a few (latent, gt_surface) slices for the post-loop MC pass.
        if do_mc and len(mc_cache) < mc_n_shapes and 'latent' in outputs:
            lat = outputs['latent'].detach()
            take = min(mc_n_shapes - len(mc_cache), lat.shape[0])
            for i in range(take):
                mc_cache.append((lat[i:i+1].clone(), surface[i].detach().cpu().numpy()))

        metric_logger.update(loss=loss_value)

    # ── Tail stats on per-point |SDF error| ──────────────────────────────────
    if near_err_chunks:
        all_errs = torch.cat(near_err_chunks)
        p99 = torch.quantile(all_errs, 0.99).item()
        p_max = all_errs.max().item()
        metric_logger.meters['loss_near_p99'] = misc.SmoothedValue(window_size=1, fmt='{value:.6f}')
        metric_logger.meters['loss_near_max'] = misc.SmoothedValue(window_size=1, fmt='{value:.6f}')
        metric_logger.meters['loss_near_p99'].update(p99)
        metric_logger.meters['loss_near_max'].update(p_max)

    # ── 64³ MC sanity on a fixed subset (cheap: ~1-2s) ───────────────────────
    mc_n_failed = None
    mc_cd_mean  = None
    if do_mc and mc_cache:
        from utils.geometry import query_sdf_grid, extract_mesh, sample_mesh_points, chamfer_l2sq
        real_model = model.module if hasattr(model, 'module') else model
        n_failed, cds = 0, []
        for lat, gt_surf_np in mc_cache:
            sdf_vol = query_sdf_grid(real_model, lat, mc_resolution, device)
            mesh = extract_mesh(sdf_vol, mc_resolution)
            if mesh is None or len(mesh.faces) == 0:
                n_failed += 1
                continue
            pred_pts = sample_mesh_points(mesh, mc_n_samples)
            gt_pts = gt_surf_np
            if gt_pts.shape[0] > mc_n_samples:
                idx = torch.randperm(gt_pts.shape[0])[:mc_n_samples].numpy()
                gt_pts = gt_pts[idx]
            cds.append(chamfer_l2sq(pred_pts, gt_pts))
        mc_n_failed = n_failed
        mc_cd_mean = float(sum(cds) / len(cds)) if cds else float('nan')
        metric_logger.meters['mc_n_failed'] = misc.SmoothedValue(window_size=1, fmt='{value:.0f}')
        metric_logger.meters['mc_cd_subset'] = misc.SmoothedValue(window_size=1, fmt='{value:.4f}')
        metric_logger.meters['mc_n_failed'].update(float(mc_n_failed))
        if cds:
            metric_logger.meters['mc_cd_subset'].update(mc_cd_mean)

    metric_logger.synchronize_between_processes()
    print("Val stats:", metric_logger)

    stats = {k: meter.global_avg for k, meter in metric_logger.meters.items()}

    if log_writer is not None:
        log_writer.add_scalar('val/loss', stats['loss'], epoch)
        if 'loss_near' in stats:
            log_writer.add_scalar('val/loss_near',    stats['loss_near'],    epoch)
            log_writer.add_scalar('val/loss_surface', stats['loss_surface'], epoch)
        if 'loss_vol' in stats:
            log_writer.add_scalar('val/loss_vol', stats['loss_vol'], epoch)
        if 'pred_neg_frac' in stats:
            log_writer.add_scalar('val/pred_neg_frac', stats['pred_neg_frac'], epoch)
        if 'loss_chamfer' in stats:
            log_writer.add_scalar('val/loss_chamfer', stats['loss_chamfer'], epoch)
        if 'loss_chamfer_concat' in stats:
            log_writer.add_scalar('val/loss_chamfer_concat', stats['loss_chamfer_concat'], epoch)
        for k in stats:
            if k.startswith('loss_chamfer_h') or k.startswith('loss_normal_pc_h'):
                log_writer.add_scalar(f'val/{k}', stats[k], epoch)
        if 'loss_occ' in stats:
            log_writer.add_scalar('val/loss_occ', stats['loss_occ'], epoch)
        if 'occ_iou' in stats:
            log_writer.add_scalar('val/occ_iou', stats['occ_iou'], epoch)
        if 'loss_convonet_occ' in stats:
            log_writer.add_scalar('val/loss_convonet_occ', stats['loss_convonet_occ'], epoch)
        if 'convonet_iou' in stats:
            log_writer.add_scalar('val/convonet_iou', stats['convonet_iou'], epoch)
        if 'sdf_sign_err' in stats:
            log_writer.add_scalar('val/sdf_sign_err', stats['sdf_sign_err'], epoch)
        if 'loss_near_p99' in stats:
            log_writer.add_scalar('val/loss_near_p99', stats['loss_near_p99'], epoch)
            log_writer.add_scalar('val/loss_near_max', stats['loss_near_max'], epoch)
        if 'mc_n_failed' in stats:
            log_writer.add_scalar('val/mc_n_failed', stats['mc_n_failed'], epoch)
        if 'mc_cd_subset' in stats:
            log_writer.add_scalar('val/mc_cd_subset', stats['mc_cd_subset'], epoch)

    return stats
