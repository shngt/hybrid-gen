import math
import torch
import torch.nn as nn

from .utils import PreNorm, Attention, FeedForward


class PointCloudPatchDecoder(nn.Module):
    """Capsule-style point cloud decoder for VecSet latents.

    Each latent vector generates a local surface patch by folding a 2D grid
    through a shared MLP. Self-attention among latents provides global
    coordination, but point generation is per-vector (no cross-attention).

    Based on 3D Point Capsule Networks (Zhao et al., CVPR 2019) / AtlasNet.

    Args:
        latent_dim: Dimension of each latent vector (D) — should match the
            transformer hidden dim (post-bottleneck), e.g. 1024.
        num_latents: Number of latent vectors (N). Default: 1024
        points_per_patch: Points generated per latent (K). Default: 16
        num_self_attn_layers: Self-attention layers before decoding. Default: 2
        num_heads: Attention heads. Default: 8
        mlp_hidden_dims: Hidden dims for the folding MLP.
        output_activation: 'tanh' (clamp to [-1,1]) or 'none'. Default: 'tanh'
        predict_centers: If True, add a per-latent 3D center offset. Default: False
    """
    def __init__(
        self,
        latent_dim: int = 1024,
        num_latents: int = 1024,
        points_per_patch: int = 16,
        num_self_attn_layers: int = 2,
        num_heads: int = 8,
        mlp_hidden_dims=None,
        output_activation: str = 'tanh',
        predict_centers: bool = False,
    ):
        super().__init__()
        if mlp_hidden_dims is None:
            mlp_hidden_dims = [512, 512, 256]

        self.num_latents = num_latents
        self.points_per_patch = points_per_patch
        self.predict_centers = predict_centers

        # Fixed uniform 2D grid on [0, 1]^2, shape (K, 2)
        grid_size = int(math.ceil(math.sqrt(points_per_patch)))
        ticks = torch.linspace(0.0, 1.0, grid_size)
        gx, gy = torch.meshgrid(ticks, ticks, indexing='ij')
        grid = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)[:points_per_patch]
        self.register_buffer('grid', grid)

        # Self-attention layers for global coordination among latents
        dim_head = latent_dim // num_heads
        self.self_attn_layers = nn.ModuleList()
        for _ in range(num_self_attn_layers):
            self.self_attn_layers.append(nn.ModuleList([
                PreNorm(latent_dim, Attention(latent_dim, heads=num_heads, dim_head=dim_head)),
                PreNorm(latent_dim, FeedForward(latent_dim)),
            ]))

        # Shared folding MLP: (D + 2) → hidden_dims → 3
        layers = []
        in_dim = latent_dim + 2
        for h in mlp_hidden_dims:
            layers.append(nn.Linear(in_dim, h))
            layers.append(nn.ReLU(inplace=True))
            in_dim = h
        layers.append(nn.Linear(in_dim, 3))
        if output_activation == 'tanh':
            layers.append(nn.Tanh())
        self.folding_mlp = nn.Sequential(*layers)

        # Optional per-latent center prediction
        if predict_centers:
            self.center_head = nn.Sequential(
                nn.LayerNorm(latent_dim),
                nn.Linear(latent_dim, 3),
                nn.Tanh(),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: latent vectors [B, N, D]  (output of VecSetAutoEncoder.learn())
        Returns:
            points: [B, N*K, 3]
        """
        B, N, D = x.shape
        K = self.points_per_patch

        # Global coordination via self-attention
        for self_attn, self_ff in self.self_attn_layers:
            x = self_attn(x) + x
            x = self_ff(x) + x

        # [K, 2] → [B, N, K, 2]
        grid = self.grid[None, None].expand(B, N, -1, -1)
        # [B, N, D] → [B, N, K, D]
        x_exp = x[:, :, None].expand(-1, -1, K, -1)

        # Fold: concat latent + grid coord, run shared MLP
        inp = torch.cat([x_exp, grid], dim=-1).reshape(B * N * K, D + 2)
        pts = self.folding_mlp(inp).reshape(B, N, K, 3)

        # Optional per-patch center translation
        if self.predict_centers:
            centers = self.center_head(x)[:, :, None]  # [B, N, 1, 3]
            pts = pts + centers

        return pts.reshape(B, N * K, 3)
