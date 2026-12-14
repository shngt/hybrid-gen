# Copyright (c) 2025, Shashank Gupta.
#
# PointNet encoder + DeepSDF-style MLP decoder autoencoder.
#
# Encoder: PointNet (Qi et al. CVPR 2017) — per-point MLP + global max-pool.
# SDF decoder: 8-layer MLP with skip connection (Park et al. CVPR 2019 DeepSDF).
# PC decoder: FC MLP following Achlioptas et al. ICML 2018 (latent_3d_points).

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .convonet import ConvONetTriplane


# ── PointNet Encoder ──────────────────────────────────────────────────────────

class PointNetEncoder(nn.Module):
    """PointNet global feature encoder.

    Architecture:
        [B, N, in_channels]
        → Conv1d(in_channels → enc_dims[0] → … → enc_dims[-1]) + BN + ReLU
        → global max-pool  →  [B, enc_dims[-1]]
        → FC(enc_dims[-1] → fc_dim → latent_dim) + BN + ReLU
    """
    def __init__(self, latent_dim: int = 256, in_channels: int = 3,
                 enc_dims: tuple = (64, 128, 1024), fc_dim: int = 512):
        super().__init__()
        convs, bns = [], []
        ch_in = in_channels
        for ch_out in enc_dims:
            convs.append(nn.Conv1d(ch_in, ch_out, 1))
            bns.append(nn.BatchNorm1d(ch_out))
            ch_in = ch_out
        self.convs = nn.ModuleList(convs)
        self.bns   = nn.ModuleList(bns)

        self.fc1 = nn.Linear(enc_dims[-1], fc_dim)
        self.fc2 = nn.Linear(fc_dim, latent_dim)
        self.bn_fc = nn.BatchNorm1d(fc_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(2, 1)                             # [B, C, N]
        for conv, bn in zip(self.convs, self.bns):
            x = F.relu(bn(conv(x)))
        x = x.max(dim=2)[0]                               # global max-pool
        x = F.relu(self.bn_fc(self.fc1(x)))
        return self.fc2(x)                                 # [B, latent_dim]


# ── DeepSDF Decoder ───────────────────────────────────────────────────────────

class DeepSDFDecoder(nn.Module):
    """8-layer MLP SDF decoder following Park et al. DeepSDF (CVPR 2019).

    Input:  latent [B, latent_dim]  +  query xyz [B, Q, 3]
    Output: SDF values [B, Q]

    Architecture:
        input = cat(latent, xyz)  — [B, Q, latent_dim+3]
        Layers 1…skip_layer:   FC(hidden) + ReLU + Dropout
        Layer skip_layer+1:    skip — cat(hidden, input) then FC(hidden) + ReLU + Dropout
        Remaining layers:      FC(hidden) + ReLU + Dropout
        Output:                FC(1) → tanh
    """
    def __init__(self, latent_dim: int = 256, hidden_dim: int = 512,
                 n_layers: int = 8, dropout: float = 0.2, skip_layer: int = 4):
        super().__init__()
        self.skip_layer = skip_layer
        in_dim = latent_dim + 3

        layers = []
        for i in range(n_layers):
            fan_in = in_dim if i == 0 else hidden_dim
            if i == skip_layer:
                fan_in += in_dim          # skip connection re-injects input
            layers.append(nn.utils.weight_norm(nn.Linear(fan_in, hidden_dim)))
        self.layers  = nn.ModuleList(layers)
        self.out     = nn.utils.weight_norm(nn.Linear(hidden_dim, 1))
        self.dropout = nn.Dropout(dropout)

    def forward(self, latent: torch.Tensor, queries: torch.Tensor) -> torch.Tensor:
        B, Q, _ = queries.shape
        lat = latent.unsqueeze(1).expand(B, Q, -1)
        x0  = torch.cat([lat, queries], dim=-1)
        x   = x0
        for i, layer in enumerate(self.layers):
            if i == self.skip_layer:
                x = torch.cat([x, x0], dim=-1)
            x = F.relu(self.dropout(layer(x)))
        return torch.tanh(self.out(x)).squeeze(-1)


# ── Point Cloud Decoder (Achlioptas et al.) ───────────────────────────────────

class PointCloudDecoder(nn.Module):
    """FC-only point cloud decoder, following Achlioptas et al. ICML 2018.

    out_channels=3: xyz only.
    out_channels=6: xyz + normals (raw — no forced normalisation).
    """
    def __init__(self, latent_dim: int = 256, hidden_dim: int = 256,
                 num_points: int = 8192, out_channels: int = 3):
        super().__init__()
        self.num_points   = num_points
        self.out_channels = out_channels
        self.fc = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, num_points * out_channels),
        )

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        B = latent.shape[0]
        return self.fc(latent).view(B, self.num_points, self.out_channels)


class MultiHeadPointCloudDecoder(nn.Module):
    """M parallel FC decoder heads on a shared latent (arXiv 2505.19057).

    Each head emits its own subset of points; the final cloud is the
    concatenation. forward() returns the concatenated cloud so the module is
    a drop-in replacement for PointCloudDecoder; forward_heads() exposes the
    per-head outputs for the per-head Chamfer loss (paper Eq. 5).
    """
    def __init__(self, latent_dim: int = 256, hidden_dim: int = 256,
                 head_sizes=(4096, 4096), out_channels: int = 3):
        super().__init__()
        self.head_sizes   = [int(n) for n in head_sizes]
        self.num_points   = sum(self.head_sizes)
        self.out_channels = out_channels
        self.heads = nn.ModuleList([
            PointCloudDecoder(latent_dim=latent_dim, hidden_dim=hidden_dim,
                              num_points=n, out_channels=out_channels)
            for n in self.head_sizes
        ])

    def forward_heads(self, latent: torch.Tensor) -> list:
        return [head(latent) for head in self.heads]

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        return torch.cat(self.forward_heads(latent), dim=1)


# ── 3D CNN Occupancy Decoder ──────────────────────────────────────────────────

class OccupancyDecoder3D(nn.Module):
    """3D CNN decoder: latent → binary occupancy grid via transposed convolutions.

    Architecture:
        [B, latent_dim] → FC → [B, base_ch, 4, 4, 4]
        → (ConvTranspose3d + BN + ReLU) × n_upsample → [B, 1, R, R, R]

    forward() returns raw logits (no activation) for use with BCE-with-logits loss.
    predict() returns sigmoid-activated occupancy probabilities.

    The output grid uses (i, j, k) → (x, y, z) mapping: grid[b, 0, i, j, k]
    = occupancy at coordinate (linspace(-1,1,R)[i], linspace(-1,1,R)[j], linspace(-1,1,R)[k]).

    Use query_at_points() to sample the grid at arbitrary 3D coordinates
    via trilinear interpolation (F.grid_sample).
    """
    def __init__(self, latent_dim: int = 256, resolution: int = 64,
                 base_channels: int = 256):
        super().__init__()
        assert resolution >= 8 and (resolution & (resolution - 1)) == 0, \
            f"resolution must be a power of 2 >= 8, got {resolution}"
        self.resolution = resolution
        n_upsample = int(math.log2(resolution)) - 2  # start from 4³

        self.fc = nn.Linear(latent_dim, base_channels * 64)  # 4³ = 64
        self.base_channels = base_channels

        blocks = []
        ch_in = base_channels
        for i in range(n_upsample):
            ch_out = max(ch_in // 2, 32)
            if i == n_upsample - 1:
                ch_out = 32  # ensure last block goes to 32
            blocks.append(nn.Sequential(
                nn.ConvTranspose3d(ch_in, ch_out, kernel_size=4, stride=2, padding=1),
                nn.BatchNorm3d(ch_out),
                nn.ReLU(inplace=True),
            ))
            ch_in = ch_out
        self.blocks = nn.Sequential(*blocks)
        self.to_occ = nn.Conv3d(ch_in, 1, kernel_size=1)

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        """Produce occupancy logits from latent.

        Args:
            latent: [B, latent_dim]
        Returns:
            logits: [B, 1, R, R, R] — raw logits (use with BCEWithLogitsLoss)
        """
        B = latent.shape[0]
        x = self.fc(latent).view(B, self.base_channels, 4, 4, 4)
        x = self.blocks(x)
        return self.to_occ(x)

    def predict(self, latent: torch.Tensor) -> torch.Tensor:
        """Produce occupancy probabilities (sigmoid-activated).

        Args:
            latent: [B, latent_dim]
        Returns:
            occ_probs: [B, 1, R, R, R] — values in [0, 1]
        """
        return torch.sigmoid(self.forward(latent))

    def query_at_points(self, occ_grid: torch.Tensor,
                        points: torch.Tensor) -> torch.Tensor:
        """Sample the occupancy grid at arbitrary 3D coordinates.

        Uses trilinear interpolation via F.grid_sample.

        Args:
            occ_grid: [B, 1, R, R, R] — logits or probabilities
            points:   [B, N, 3] coordinates in [-1, 1]³
        Returns:
            values: [B, N]
        """
        B, N, _ = points.shape
        # grid_sample convention: last dim is (x_w, y_h, z_d) mapping to (W, H, D).
        # Our grid convention: dim2=x, dim3=y, dim4=z. So we flip to (z, y, x).
        grid = points[:, :, [2, 1, 0]].view(B, N, 1, 1, 3)
        sampled = F.grid_sample(occ_grid, grid, align_corners=True,
                                mode='bilinear', padding_mode='border')
        return sampled.view(B, N)


# ── FiLM Occupancy Decoder ───────────────────────────────────────────────────

class OccGridDecoderFiLM(nn.Module):
    """Learned constant grid + FiLM conditioning → 64³ occupancy via ConvTranspose3D.

    Architecture:
        constant: learnable parameter [1, C, 4, 4, 4]
        FiLM MLP: latent → (scale, shift) per channel → modulate constant
        4× ConvTranspose3d(stride=2): 4³ → 8³ → 16³ → 32³ → 64³
        Final Conv3d(1): logits

    forward() returns raw logits for BCEWithLogitsLoss.
    predict() returns sigmoid probabilities.
    """
    def __init__(self, latent_dim: int = 256, base_channels: int = 64):
        super().__init__()
        C = base_channels
        self.constant = nn.Parameter(torch.randn(1, C, 4, 4, 4) * 0.02)

        # FiLM: predict per-channel scale and shift from latent
        self.film_mlp = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.ReLU(inplace=True),
            nn.Linear(latent_dim, 2 * C),
        )

        # Upsample stack: 4³ → 8³ → 16³ → 32³ → 64³
        C2 = C // 2
        ch = [C, C2, C2, C2, C2]
        blocks = []
        for i in range(4):
            blocks.append(nn.Sequential(
                nn.ConvTranspose3d(ch[i], ch[i + 1], kernel_size=4, stride=2, padding=1),
                nn.BatchNorm3d(ch[i + 1]),
                nn.ReLU(inplace=True),
            ))
        self.blocks = nn.Sequential(*blocks)
        self.to_occ = nn.Conv3d(ch[-1], 1, kernel_size=1)

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        B = latent.shape[0]
        film = self.film_mlp(latent)  # [B, 2*C]
        C = self.constant.shape[1]
        scale = film[:, :C].view(B, C, 1, 1, 1)
        shift = film[:, C:].view(B, C, 1, 1, 1)
        x = self.constant.expand(B, -1, -1, -1, -1) * (1 + scale) + shift
        x = self.blocks(x)
        return self.to_occ(x)  # [B, 1, 64, 64, 64]

    def predict(self, latent: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.forward(latent))


# ── DCGAN-style Occupancy Decoder ────────────────────────────────────────────

class OccGridDecoderDCGAN(nn.Module):
    """DCGAN-style decoder: FC reshape → ConvTranspose3D stack → 64³ occupancy.

    Architecture:
        FC: latent → (C_base * 4³), reshape to [B, C_base, 4, 4, 4]
        4× ConvTranspose3d(stride=2): 4³ → 8³ → 16³ → 32³ → 64³
        Final Conv3d(1): logits

    forward() returns raw logits for BCEWithLogitsLoss.
    predict() returns sigmoid probabilities.
    """
    def __init__(self, latent_dim: int = 256, base_channels: int = 64):
        super().__init__()
        C = base_channels
        self.base_channels = C
        self.fc = nn.Linear(latent_dim, C * 4 * 4 * 4)

        # Upsample stack: 4³ → 8³ → 16³ → 32³ → 64³
        C2 = C // 2
        ch = [C, C2, C2, C2, C2]
        blocks = []
        for i in range(4):
            blocks.append(nn.Sequential(
                nn.ConvTranspose3d(ch[i], ch[i + 1], kernel_size=4, stride=2, padding=1),
                nn.BatchNorm3d(ch[i + 1]),
                nn.ReLU(inplace=True),
            ))
        self.blocks = nn.Sequential(*blocks)
        self.to_occ = nn.Conv3d(ch[-1], 1, kernel_size=1)

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        B = latent.shape[0]
        x = self.fc(latent).view(B, self.base_channels, 4, 4, 4)
        x = self.blocks(x)
        return self.to_occ(x)  # [B, 1, 64, 64, 64]

    def predict(self, latent: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.forward(latent))


class DecoderProjection(nn.Module):
    """Decoder-specific 2-layer residual MLP: out = z + fc2(ReLU(fc1(z))).

    Initialized near-identity: fc2 weights and bias are zeroed so the module
    passes z through unchanged at the start of training.  Each decoder gets
    its own instance so it can develop a private "view" of the shared latent.
    """
    def __init__(self, dim: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return z + self.fc2(F.relu(self.fc1(z)))


class OccGridDecoderDCGANSlim(nn.Module):
    """Slim DCGAN: low-rank bottleneck FC, then expand channels at first ConvT.

    Decouples the bottleneck channel count from the upsample-stack channel count.
    The default DCGAN keeps both at C=64 (large), so the FC layer dominates the
    parameter budget (~76% of decoder params). Here:

        FC: latent → (C_bot · 4³)            with C_bot small (e.g. 4)
        ConvT3d(C_bot → C, k=4, s=2):  4³ → 8³  (channel expansion)
        3× ConvT3d(C → C, k=4, s=2):  8³ → 64³
        Conv3d(C → 1, k=1):           per-voxel logit

    With latent=256, C_bot=4, C=32 the decoder is ~270k params (vs ~1.38M for
    OccGridDecoderDCGAN with base=64) — a 5× reduction concentrated on the FC.
    """
    def __init__(self, latent_dim: int = 256, base_channels: int = 32,
                 bottleneck_channels: int = 4):
        super().__init__()
        C_bot = bottleneck_channels
        C     = base_channels
        self.bottleneck_channels = C_bot
        self.base_channels       = C
        self.fc = nn.Linear(latent_dim, C_bot * 4 * 4 * 4)

        # Upsample stack: 4³ → 8³ → 16³ → 32³ → 64³
        ch = [C_bot, C, C, C, C]
        blocks = []
        for i in range(4):
            blocks.append(nn.Sequential(
                nn.ConvTranspose3d(ch[i], ch[i + 1], kernel_size=4, stride=2, padding=1),
                nn.BatchNorm3d(ch[i + 1]),
                nn.ReLU(inplace=True),
            ))
        self.blocks = nn.Sequential(*blocks)
        self.to_occ = nn.Conv3d(ch[-1], 1, kernel_size=1)

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        B = latent.shape[0]
        x = self.fc(latent).view(B, self.bottleneck_channels, 4, 4, 4)
        x = self.blocks(x)
        return self.to_occ(x)

    def predict(self, latent: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.forward(latent))


class OccGridDecoderDCGAN_GN(nn.Module):
    """Same as OccGridDecoderDCGAN but with GroupNorm instead of BatchNorm.

    Avoids batch-statistics interference when joint training changes the
    latent distribution seen by the occ decoder (H3 diagnostic variant).
    Uses groups=min(C2, 8) — safe for the default C2=32.
    """
    def __init__(self, latent_dim: int = 256, base_channels: int = 64):
        super().__init__()
        C = base_channels
        self.base_channels = C
        self.fc = nn.Linear(latent_dim, C * 4 * 4 * 4)

        C2 = C // 2
        ch = [C, C2, C2, C2, C2]
        blocks = []
        for i in range(4):
            n_groups = min(ch[i + 1], 8)
            blocks.append(nn.Sequential(
                nn.ConvTranspose3d(ch[i], ch[i + 1], kernel_size=4, stride=2, padding=1),
                nn.GroupNorm(n_groups, ch[i + 1]),
                nn.ReLU(inplace=True),
            ))
        self.blocks = nn.Sequential(*blocks)
        self.to_occ = nn.Conv3d(ch[-1], 1, kernel_size=1)

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        B = latent.shape[0]
        x = self.fc(latent).view(B, self.base_channels, 4, 4, 4)
        x = self.blocks(x)
        return self.to_occ(x)

    def predict(self, latent: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.forward(latent))


# ── Full Autoencoder ──────────────────────────────────────────────────────────

class PointNetAutoEncoder(nn.Module):
    """PointNet encoder + DeepSDF decoder + optional PC decoder + optional occupancy decoder.

    Compatible with engine_ae.py: forward(pc, queries) →
        {'o': sdf_values [B, Q], 'pc': pc_pred [B, num_pc_points, 3 or 6],
         'occ': occ_logits [B, 1, R, R, R] (if occupancy decoder present)}
    """
    def __init__(
        self,
        latent_dim: int = 256,
        # Encoder
        enc_dims: tuple = (64, 128, 1024),
        enc_fc_dim: int = 512,
        # SDF decoder
        sdf_hidden_dim: int = 512,
        n_sdf_layers: int = 8,
        sdf_dropout: float = 0.2,
        sdf_skip_layer: int = 4,
        # PC decoder
        pc_hidden_dim: int = 256,
        num_pc_points: int = 8192,
        pc_head_sizes: list = None,
        # Surfel mode
        use_normals: bool = False,
        # Occupancy decoder
        voxel_resolution: int = 0,
        voxel_base_channels: int = 256,
        voxel_bottleneck_channels: int = 4,
        occ_decoder_type: str = 'none',
        # Occ-private latent dims: encoder emits latent_dim + occ_private_dim;
        # SDF/PC read only the first latent_dim (shared), occ reads all of it, so
        # the extra dims receive gradient only from occ (dedicated capacity).
        occ_private_dim: int = 0,
        # Decoder-specific latent projections (Intervention A)
        use_dec_projections: bool = False,
        # ConvONet tri-plane occupancy head (parallel branch with its own encoder)
        use_convonet: bool = False,
        convonet_c_dim: int = 32,
        convonet_plane_resolution: int = 64,
        convonet_encoder_hidden_dim: int = 32,
        convonet_encoder_n_blocks: int = 5,
        convonet_unet_depth: int = 4,
        convonet_unet_start_filts: int = 32,
        convonet_unet_merge_mode: str = 'concat',
        convonet_decoder_hidden_size: int = 32,
        convonet_decoder_n_blocks: int = 5,
        convonet_decoder_sample_mode: str = 'bilinear',
        convonet_padding: float = 0.1,
        convonet_coord_scale: float = 0.5,
        convonet_scatter_type: str = 'max',
    ):
        super().__init__()
        in_channels  = 6 if use_normals else 3
        out_channels = 6 if use_normals else 3
        self.use_normals = use_normals
        self.use_dec_projections = use_dec_projections

        # Occ-private dims: encoder produces latent_dim (shared) + occ_private_dim.
        self.latent_dim = latent_dim
        self.occ_private_dim = occ_private_dim
        enc_out = latent_dim + occ_private_dim

        self.encoder = PointNetEncoder(
            latent_dim=enc_out, in_channels=in_channels,
            enc_dims=enc_dims, fc_dim=enc_fc_dim,
        )
        self.sdf_decoder = DeepSDFDecoder(
            latent_dim=latent_dim, hidden_dim=sdf_hidden_dim,
            n_layers=n_sdf_layers, dropout=sdf_dropout,
            skip_layer=sdf_skip_layer,
        )
        self.pc_head_sizes = list(pc_head_sizes) if pc_head_sizes else None
        if self.pc_head_sizes:
            self.pc_decoder = MultiHeadPointCloudDecoder(
                latent_dim=latent_dim, hidden_dim=pc_hidden_dim,
                head_sizes=self.pc_head_sizes, out_channels=out_channels,
            )
            if self.pc_decoder.num_points != num_pc_points:
                print(f"[pc_decoder] multi-head total {self.pc_decoder.num_points} "
                      f"!= decoder.num_pc_points {num_pc_points} — head_sizes take precedence")
        else:
            self.pc_decoder = PointCloudDecoder(
                latent_dim=latent_dim, hidden_dim=pc_hidden_dim,
                num_points=num_pc_points, out_channels=out_channels,
            )

        # Occupancy decoder selection — reads the FULL encoder output (shared +
        # occ-private dims), so its input dim is enc_out (= latent_dim + occ_private_dim).
        if occ_decoder_type == 'dcgan_gn':
            self.occ_decoder = OccGridDecoderDCGAN_GN(
                latent_dim=enc_out, base_channels=voxel_base_channels)
        elif occ_decoder_type == 'flexible':
            self.occ_decoder = OccupancyDecoder3D(
                latent_dim=enc_out, resolution=voxel_resolution,
                base_channels=voxel_base_channels)
        elif occ_decoder_type == 'dcgan_slim':
            self.occ_decoder = OccGridDecoderDCGANSlim(
                latent_dim=enc_out,
                base_channels=voxel_base_channels,
                bottleneck_channels=voxel_bottleneck_channels,
            )
        else:
            self.occ_decoder = OccGridDecoderDCGAN(
                latent_dim=enc_out, base_channels=voxel_base_channels
            )
        # Backward compat: expose as voxel_decoder for eval scripts
        self.voxel_decoder = self.occ_decoder

        # Per-decoder latent projections (optional, near-identity init)
        if use_dec_projections:
            self.proj_sdf = DecoderProjection(latent_dim)
            self.proj_pc  = DecoderProjection(latent_dim)
            self.proj_occ = DecoderProjection(enc_out)
        else:
            self.proj_sdf = self.proj_pc = self.proj_occ = None

        # ConvONet tri-plane head — parallel branch (its own LocalPoolPointnet
        # encoder + 2D U-Nets + LocalDecoder). Not connected to the shared
        # PointNet latent for now; bridging is deferred to a follow-up PR.
        self.use_convonet = use_convonet
        if use_convonet:
            self.convonet = ConvONetTriplane(
                c_dim=convonet_c_dim,
                plane_resolution=convonet_plane_resolution,
                encoder_hidden_dim=convonet_encoder_hidden_dim,
                encoder_n_blocks=convonet_encoder_n_blocks,
                unet_depth=convonet_unet_depth,
                unet_start_filts=convonet_unet_start_filts,
                unet_merge_mode=convonet_unet_merge_mode,
                decoder_hidden_size=convonet_decoder_hidden_size,
                decoder_n_blocks=convonet_decoder_n_blocks,
                decoder_sample_mode=convonet_decoder_sample_mode,
                padding=convonet_padding,
                coord_scale=convonet_coord_scale,
                scatter_type=convonet_scatter_type,
            )
        else:
            self.convonet = None

    def forward(self, pc: torch.Tensor, queries: torch.Tensor = None,
                block_size: int = 100000, active=None,
                convonet_inputs: torch.Tensor = None,
                convonet_queries: torch.Tensor = None) -> dict:
        """
        active: iterable of decoder names to run. None runs all available.
                Supported keys: 'sdf', 'pc', 'occ', 'convonet'. Inactive
                decoders are skipped entirely (no forward, no activations).

        ConvONet branch is parallel: it uses its own encoder on
        `convonet_inputs` and queries `convonet_queries`. The shared PointNet
        encoder forward is skipped if only 'convonet' is active.
        """
        if active is None:
            active = {'sdf', 'pc', 'occ'}
            if self.use_convonet:
                active.add('convonet')
        else:
            active = set(active)

        result = {}

        # Shared PointNet encoder is only needed for sdf/pc/occ branches.
        need_shared_latent = bool(active & {'sdf', 'pc', 'occ'})
        if need_shared_latent:
            full_latent = self.encoder(pc)                 # [B, latent_dim + occ_private_dim]
            latent = full_latent[:, :self.latent_dim]      # shared latent (SDF/PC)
            # Expose the shared latent (consistency/probes/flow read this).
            result['latent'] = latent

        if 'sdf' in active:
            if queries is None:
                raise ValueError("queries must be provided when 'sdf' is active")
            z_sdf = self.proj_sdf(latent) if self.proj_sdf is not None else latent
            if queries.shape[1] > block_size:
                chunks = []
                for i in range(math.ceil(queries.shape[1] / block_size)):
                    q_chunk = queries[:, i*block_size:(i+1)*block_size]
                    chunks.append(self.sdf_decoder(z_sdf, q_chunk))
                result['o'] = torch.cat(chunks, dim=1)
            else:
                result['o'] = self.sdf_decoder(z_sdf, queries)

        if 'pc' in active:
            z_pc = self.proj_pc(latent) if self.proj_pc is not None else latent
            if isinstance(self.pc_decoder, MultiHeadPointCloudDecoder):
                head_outs = self.pc_decoder.forward_heads(z_pc)
                result['pc_heads'] = head_outs
                result['pc'] = torch.cat(head_outs, dim=1)
            else:
                result['pc'] = self.pc_decoder(z_pc)

        if 'occ' in active and self.occ_decoder is not None:
            # occ reads the FULL encoder output (shared + occ-private dims).
            z_occ = self.proj_occ(full_latent) if self.proj_occ is not None else full_latent
            result['occ'] = self.occ_decoder(z_occ)

        if 'convonet' in active and self.convonet is not None:
            if convonet_inputs is None or convonet_queries is None:
                raise ValueError(
                    "convonet_inputs and convonet_queries must be provided "
                    "when 'convonet' is active")
            result['convonet_logits'] = self.convonet(
                convonet_inputs, convonet_queries)

        return result


# ── Factory function ─────────────────────────────────────────────────────────

def pointnet_deepsdf(pc_size=8192, num_pc_points=8192, use_checkpoint=False,
                     use_normals=False, latent_dim=256, enc_dims=(64, 128, 1024),
                     enc_fc_dim=512, sdf_hidden_dim=512, n_sdf_layers=8,
                     sdf_dropout=0.2, sdf_skip_layer=4, pc_hidden_dim=256,
                     pc_head_sizes=None,
                     voxel_resolution=0, voxel_base_channels=256,
                     voxel_bottleneck_channels=4,
                     occ_decoder_type='none', occ_private_dim=0,
                     use_dec_projections=False,
                     use_convonet=False, convonet_c_dim=32,
                     convonet_plane_resolution=64,
                     convonet_encoder_hidden_dim=32,
                     convonet_encoder_n_blocks=5,
                     convonet_unet_depth=4, convonet_unet_start_filts=32,
                     convonet_unet_merge_mode='concat',
                     convonet_decoder_hidden_size=32,
                     convonet_decoder_n_blocks=5,
                     convonet_decoder_sample_mode='bilinear',
                     convonet_padding=0.1, convonet_coord_scale=0.5,
                     convonet_scatter_type='max',
                     qk_norm=False):  # absorbed for API parity; PointNet has no attention
    """Fully configurable PointNet + DeepSDF autoencoder."""
    return PointNetAutoEncoder(
        latent_dim=latent_dim, enc_dims=tuple(enc_dims),
        enc_fc_dim=enc_fc_dim, sdf_hidden_dim=sdf_hidden_dim,
        n_sdf_layers=n_sdf_layers, sdf_dropout=sdf_dropout,
        sdf_skip_layer=sdf_skip_layer, pc_hidden_dim=pc_hidden_dim,
        num_pc_points=num_pc_points, pc_head_sizes=pc_head_sizes,
        use_normals=use_normals,
        voxel_resolution=voxel_resolution,
        voxel_base_channels=voxel_base_channels,
        voxel_bottleneck_channels=voxel_bottleneck_channels,
        occ_decoder_type=occ_decoder_type,
        occ_private_dim=occ_private_dim,
        use_dec_projections=use_dec_projections,
        use_convonet=use_convonet,
        convonet_c_dim=convonet_c_dim,
        convonet_plane_resolution=convonet_plane_resolution,
        convonet_encoder_hidden_dim=convonet_encoder_hidden_dim,
        convonet_encoder_n_blocks=convonet_encoder_n_blocks,
        convonet_unet_depth=convonet_unet_depth,
        convonet_unet_start_filts=convonet_unet_start_filts,
        convonet_unet_merge_mode=convonet_unet_merge_mode,
        convonet_decoder_hidden_size=convonet_decoder_hidden_size,
        convonet_decoder_n_blocks=convonet_decoder_n_blocks,
        convonet_decoder_sample_mode=convonet_decoder_sample_mode,
        convonet_padding=convonet_padding,
        convonet_coord_scale=convonet_coord_scale,
        convonet_scatter_type=convonet_scatter_type,
    )
