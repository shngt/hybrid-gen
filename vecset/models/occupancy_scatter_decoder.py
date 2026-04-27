"""Occupancy decoder via FPS-coordinate scatter + 3D U-Net.

Permutation-invariant on the latent set: scatters by FPS coordinate (not by slot
index) into a low-resolution grid, then processes with a 3D U-Net to dense
occupancy logits.

Architecturally distinct from the SDF head (cross-attention) and the point-cloud
head (folding) — its primary operators are coordinate scatter and 3D convolution.

Pair with `VecSetAutoEncoder.encode()`: the encoder now returns
`bottleneck['q']` (FPS anchor positions in [-1,1]^3) alongside `bottleneck['x']`
(the latent set). After running `learn(x)`, feed `(Z, Q) = (latent_set, q)` to
this decoder.
"""

from __future__ import annotations
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def _gn(channels: int) -> nn.GroupNorm:
    return nn.GroupNorm(min(8, channels), channels)


class _ResBlock3d(nn.Module):
    def __init__(self, c_in: int, c_out: Optional[int] = None):
        super().__init__()
        c_out = c_out if c_out is not None else c_in
        self.norm1 = _gn(c_in)
        self.conv1 = nn.Conv3d(c_in, c_out, kernel_size=3, padding=1)
        self.norm2 = _gn(c_out)
        self.conv2 = nn.Conv3d(c_out, c_out, kernel_size=3, padding=1)
        self.skip = (
            nn.Conv3d(c_in, c_out, kernel_size=1)
            if c_in != c_out else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.gelu(self.norm1(x)))
        h = self.conv2(F.gelu(self.norm2(h)))
        return h + self.skip(x)


class _MultiHeadSelfAttn3d(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, D, H, W = x.shape
        h = x.flatten(2).transpose(1, 2)            # [B, D*H*W, C]
        h_norm = self.norm(h)
        h_attn, _ = self.attn(h_norm, h_norm, h_norm, need_weights=False)
        h = h + h_attn
        return h.transpose(1, 2).contiguous().view(B, C, D, H, W)


class OccupancyScatterDecoder(nn.Module):
    """Maps an unordered VecSet latent set + FPS anchor positions to a dense
    occupancy logit grid via coordinate scatter + 3D U-Net.

    Permutation invariance: the scatter is keyed by FPS coordinate, not by slot
    index, so any permutation π applied jointly to (Z, Q) yields the same output
    (modulo non-deterministic floating-point reordering in `scatter_add_`,
    especially under CUDA atomicAdd; differences are at FP-noise scale).
    Sub-cell precision is preserved via trilinear splat weights when
    `use_trilinear_scatter=True`.

    Inputs (forward):
        Z: [B, N, latent_dim] — unordered latent set (e.g. N=1024, latent_dim=32).
        Q: [B, N, 3]          — paired FPS anchor positions in [-1, 1]^3.
                                Treated as non-learned metadata by default.
                                With `learnable_offsets=True`, a tanh-bounded
                                ε=0.05 per-token correction is added.

    Output (forward):
        occupancy_logits: [B, 1, R, R, R] — raw logits (no sigmoid).
    """

    def __init__(
        self,
        latent_dim: int = 32,
        num_latents: int = 1024,
        scatter_resolution: int = 16,
        output_resolution: int = 64,
        feature_dim: int = 64,
        learnable_offsets: bool = False,
        use_trilinear_scatter: bool = True,
    ):
        super().__init__()
        if output_resolution not in (64, 128):
            raise ValueError(f"output_resolution must be 64 or 128, got {output_resolution}")

        self.latent_dim = latent_dim
        self.num_latents = num_latents
        self.G = scatter_resolution
        self.R = output_resolution
        self.C = feature_dim
        self.learnable_offsets = learnable_offsets
        self.use_trilinear_scatter = use_trilinear_scatter

        C = feature_dim

        # Stage 0 ----------------------------------------------------------------
        self.feat_proj = nn.Linear(latent_dim, C)
        if learnable_offsets:
            self.offset_proj = nn.Linear(latent_dim, 3)

        # Stage 1: smoothing at G^3 ---------------------------------------------
        self.scatter_smooth = nn.Sequential(
            _ResBlock3d(C),
            _ResBlock3d(C),
        )

        # Stage 2: encoder downs (G -> G/2 -> G/4) -------------------------------
        self.down1 = nn.Conv3d(C, 2 * C, kernel_size=3, stride=2, padding=1)
        self.enc1 = nn.Sequential(_ResBlock3d(2 * C), _ResBlock3d(2 * C))
        self.down2 = nn.Conv3d(2 * C, 4 * C, kernel_size=3, stride=2, padding=1)
        self.enc2 = nn.Sequential(_ResBlock3d(4 * C), _ResBlock3d(4 * C))

        # Bottleneck -------------------------------------------------------------
        self.bot1 = _ResBlock3d(4 * C)
        self.bot_attn = _MultiHeadSelfAttn3d(4 * C, heads=8)
        self.bot2 = _ResBlock3d(4 * C)

        # Decoder ups (G/4 -> G/2 -> G -> 2G) ------------------------------------
        # Channel arithmetic forces D3 to fuse with the G/2 skip (E2-level, 2C
        # channels), and D2 to fuse with the G skip (E1-level, C channels).
        self.up3 = nn.ConvTranspose3d(4 * C, 2 * C, kernel_size=4, stride=2, padding=1)
        self.fuse3 = nn.Conv3d(4 * C, 2 * C, kernel_size=1)
        self.dec3 = _ResBlock3d(2 * C)

        self.up2 = nn.ConvTranspose3d(2 * C, C, kernel_size=4, stride=2, padding=1)
        self.fuse2 = nn.Conv3d(2 * C, C, kernel_size=1)
        self.dec2 = _ResBlock3d(C)

        self.up1 = nn.ConvTranspose3d(C, C // 2, kernel_size=4, stride=2, padding=1)
        self.dec1 = _ResBlock3d(C // 2)

        # Stage 3: upsample to R -------------------------------------------------
        self.up_to_64 = nn.Sequential(
            nn.ConvTranspose3d(C // 2, C // 4, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(4, C // 4),
            nn.GELU(),
        )
        if output_resolution == 128:
            self.up_to_128 = nn.Sequential(
                nn.ConvTranspose3d(C // 4, C // 8, kernel_size=4, stride=2, padding=1),
                nn.GroupNorm(4, C // 8),
                nn.GELU(),
            )
            head_in = C // 8
        else:
            self.up_to_128 = None
            head_in = C // 4
        self.head = nn.Conv3d(head_in, 1, kernel_size=1)

    def _scatter(self, Q: torch.Tensor, F_feat: torch.Tensor) -> torch.Tensor:
        """Scatter per-anchor features into a [B, C, G, G, G] grid.

        Trilinear: each anchor splats to its 8 corner cells with weights
        summing to 1; cell value = weighted mean.
        Hard: each anchor lands in one cell; cell value = mean of arrivals.
        """
        B, N, _ = Q.shape
        C, G = self.C, self.G
        device = Q.device
        dtype = F_feat.dtype

        g_m = (Q + 1.0) * 0.5 * (G - 1)              # [B, N, 3] in [0, G-1]
        F_perm = F_feat.transpose(1, 2).contiguous() # [B, C, N]

        if self.use_trilinear_scatter:
            g0 = torch.floor(g_m).clamp(0, G - 2).long()
            t = g_m - g0.float()                     # [B, N, 3] in [0, 1]
            V_flat = torch.zeros(B, C, G * G * G, device=device, dtype=dtype)
            W_flat = torch.zeros(B, G * G * G, device=device, dtype=dtype)
            for dx in (0, 1):
                for dy in (0, 1):
                    for dz in (0, 1):
                        wx = (1.0 - t[..., 0]) if dx == 0 else t[..., 0]
                        wy = (1.0 - t[..., 1]) if dy == 0 else t[..., 1]
                        wz = (1.0 - t[..., 2]) if dz == 0 else t[..., 2]
                        w = (wx * wy * wz).contiguous()           # [B, N]
                        cx = g0[..., 0] + dx
                        cy = g0[..., 1] + dy
                        cz = g0[..., 2] + dz
                        flat_idx = (cx * G + cy) * G + cz         # [B, N]
                        idx_v = flat_idx.unsqueeze(1).expand(B, C, N)
                        V_flat.scatter_add_(2, idx_v, F_perm * w.unsqueeze(1))
                        W_flat.scatter_add_(1, flat_idx, w)
            V_G = V_flat / (W_flat.unsqueeze(1) + 1e-5)
        else:
            cell = torch.floor(g_m).clamp(0, G - 1).long()
            flat_idx = (cell[..., 0] * G + cell[..., 1]) * G + cell[..., 2]
            V_flat = torch.zeros(B, C, G * G * G, device=device, dtype=dtype)
            cnt = torch.zeros(B, G * G * G, device=device, dtype=dtype)
            idx_v = flat_idx.unsqueeze(1).expand(B, C, N)
            V_flat.scatter_add_(2, idx_v, F_perm)
            cnt.scatter_add_(1, flat_idx, torch.ones(B, N, device=device, dtype=dtype))
            V_G = V_flat / (cnt.unsqueeze(1) + 1e-5)

        return V_G.view(B, C, G, G, G)

    def forward(self, Z: torch.Tensor, Q: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            Z: [B, N, latent_dim] unordered latent set.
            Q: [B, N, 3] FPS anchor positions in [-1, 1]^3 (paired with Z).

        Returns:
            occupancy_logits: [B, 1, R, R, R] raw logits (no sigmoid).
        """
        B, N, D = Z.shape
        assert D == self.latent_dim, f"latent_dim mismatch: got {D}, expected {self.latent_dim}"
        assert Q.shape == (B, N, 3), f"Q shape {tuple(Q.shape)} != {(B, N, 3)}"

        # Stage 0
        F_feat = self.feat_proj(Z)                        # [B, N, C]
        if self.learnable_offsets:
            dq = torch.tanh(self.offset_proj(Z)) * 0.05   # bounded ε of unit cube
            Q = Q + dq

        # Stage 1
        V_G = self._scatter(Q, F_feat)                    # [B, C, G, G, G]
        E1 = self.scatter_smooth(V_G)                     # [B, C, G, G, G]

        # Stage 2
        E2 = self.enc1(self.down1(E1))                    # [B, 2C, G/2, G/2, G/2]
        E3 = self.enc2(self.down2(E2))                    # [B, 4C, G/4, G/4, G/4]

        # Bottleneck
        h = self.bot1(E3)
        h = self.bot_attn(h)
        h = self.bot2(h)                                  # [B, 4C, G/4, ...]

        # Decoder
        d = self.up3(h)                                   # [B, 2C, G/2]
        d = self.dec3(self.fuse3(torch.cat([d, E2], dim=1)))
        d = self.up2(d)                                   # [B,  C, G]
        d = self.dec2(self.fuse2(torch.cat([d, E1], dim=1)))
        d = self.dec1(self.up1(d))                        # [B, C/2, 2G = 32]

        # Stage 3
        d = self.up_to_64(d)                              # [B, C/4, 64]
        if self.up_to_128 is not None:
            d = self.up_to_128(d)                         # [B, C/8, 128]
        return self.head(d)                               # [B, 1, R, R, R]


# ============================================================================
# Tests
# ============================================================================
if __name__ == "__main__":
    torch.manual_seed(0)

    def _passfail(name: str, ok: bool, reason: str = ""):
        tag = "PASS" if ok else "FAIL"
        suffix = f": {reason}" if reason else ""
        print(f"{tag} {name}{suffix}")

    # 1. Param count -------------------------------------------------------
    dec = OccupancyScatterDecoder(output_resolution=64)
    total = sum(p.numel() for p in dec.parameters())
    print(f"Total parameters: {total/1e6:.2f} M")
    _passfail(
        "param_count",
        9e6 <= total <= 11e6,
        f"got {total/1e6:.2f} M, target 9-11 M",
    )

    # 2. Forward shape R=64 -----------------------------------------------
    B, N, D = 2, 1024, 32
    Z = torch.randn(B, N, D)
    Q = torch.rand(B, N, 3) * 2 - 1
    out = dec(Z, Q)
    _passfail(
        "forward_R64",
        out.shape == (B, 1, 64, 64, 64),
        f"shape={tuple(out.shape)}",
    )

    # 3. Forward shape R=128 ----------------------------------------------
    dec128 = OccupancyScatterDecoder(output_resolution=128)
    out128 = dec128(Z, Q)
    _passfail(
        "forward_R128",
        out128.shape == (B, 1, 128, 128, 128),
        f"shape={tuple(out128.shape)}",
    )

    # 4. Permutation invariance -------------------------------------------
    dec.eval()
    with torch.no_grad():
        out_a = dec(Z, Q)
        perm = torch.randperm(N)
        out_b = dec(Z[:, perm, :], Q[:, perm, :])
        max_abs_diff = (out_a - out_b).abs().max().item()
    print(f"max abs diff (perm): {max_abs_diff:.3e}")
    _passfail(
        "perm_invariance",
        torch.allclose(out_a, out_b, atol=1e-5),
        f"max_abs={max_abs_diff:.3e}",
    )

    # 5. Gradient flow -----------------------------------------------------
    dec.train()
    out = dec(Z, Q)
    out.mean().backward()
    missing = [n for n, p in dec.named_parameters() if p.requires_grad and p.grad is None]
    _passfail(
        "grad_flow",
        len(missing) == 0,
        f"missing={missing[:3]}{' ...' if len(missing) > 3 else ''}",
    )

    # 6. Trilinear vs hard scatter ----------------------------------------
    dec_hard = OccupancyScatterDecoder(use_trilinear_scatter=False)
    out_tri = dec(Z, Q)
    out_hard = dec_hard(Z, Q)
    _passfail(
        "trilinear_vs_hard",
        out_tri.shape == out_hard.shape == (B, 1, 64, 64, 64),
        f"tri={tuple(out_tri.shape)} hard={tuple(out_hard.shape)}",
    )

    # 7. GPU smoke test ---------------------------------------------------
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        dec_g = OccupancyScatterDecoder().cuda()
        Bg = 4
        Zg = torch.randn(Bg, 1024, 32, device='cuda')
        Qg = torch.rand(Bg, 1024, 3, device='cuda') * 2 - 1
        outg = dec_g(Zg, Qg)
        outg.mean().backward()
        peak_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
        print(f"GPU peak memory: {peak_mb:.1f} MB")
        _passfail(
            "gpu_smoke",
            outg.shape == (Bg, 1, 64, 64, 64),
            f"shape={tuple(outg.shape)} peak={peak_mb:.1f} MB",
        )
    else:
        print("SKIP gpu_smoke: CUDA unavailable")
