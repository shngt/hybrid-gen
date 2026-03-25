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


# ── Full Autoencoder ──────────────────────────────────────────────────────────

class PointNetAutoEncoder(nn.Module):
    """PointNet encoder + DeepSDF decoder + optional PC decoder.

    Compatible with engine_ae.py: forward(pc, queries) →
        {'o': sdf_values [B, Q], 'pc': pc_pred [B, num_pc_points, 3 or 6]}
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
        # Surfel mode
        use_normals: bool = False,
    ):
        super().__init__()
        in_channels  = 6 if use_normals else 3
        out_channels = 6 if use_normals else 3
        self.use_normals = use_normals

        self.encoder = PointNetEncoder(
            latent_dim=latent_dim, in_channels=in_channels,
            enc_dims=enc_dims, fc_dim=enc_fc_dim,
        )
        self.sdf_decoder = DeepSDFDecoder(
            latent_dim=latent_dim, hidden_dim=sdf_hidden_dim,
            n_layers=n_sdf_layers, dropout=sdf_dropout,
            skip_layer=sdf_skip_layer,
        )
        self.pc_decoder = PointCloudDecoder(
            latent_dim=latent_dim, hidden_dim=pc_hidden_dim,
            num_points=num_pc_points, out_channels=out_channels,
        )

    def forward(self, pc: torch.Tensor, queries: torch.Tensor,
                block_size: int = 100000) -> dict:
        latent = self.encoder(pc)

        if queries.shape[1] > block_size:
            chunks = []
            for i in range(math.ceil(queries.shape[1] / block_size)):
                q_chunk = queries[:, i*block_size:(i+1)*block_size]
                chunks.append(self.sdf_decoder(latent, q_chunk))
            o = torch.cat(chunks, dim=1)
        else:
            o = self.sdf_decoder(latent, queries)

        pc_pred = self.pc_decoder(latent)
        return {'o': o, 'pc': pc_pred, 'latent': latent}


# ── Factory function ─────────────────────────────────────────────────────────

def pointnet_deepsdf(pc_size=8192, num_pc_points=8192, use_checkpoint=False,
                     use_normals=False, latent_dim=256, enc_dims=(64, 128, 1024),
                     enc_fc_dim=512, sdf_hidden_dim=512, n_sdf_layers=8,
                     sdf_dropout=0.2, sdf_skip_layer=4, pc_hidden_dim=256):
    """Fully configurable PointNet + DeepSDF autoencoder."""
    return PointNetAutoEncoder(
        latent_dim=latent_dim, enc_dims=tuple(enc_dims),
        enc_fc_dim=enc_fc_dim, sdf_hidden_dim=sdf_hidden_dim,
        n_sdf_layers=n_sdf_layers, sdf_dropout=sdf_dropout,
        sdf_skip_layer=sdf_skip_layer, pc_hidden_dim=pc_hidden_dim,
        num_pc_points=num_pc_points, use_normals=use_normals,
    )
