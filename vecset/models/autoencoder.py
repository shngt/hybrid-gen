# Copyright (c) 2025, Biao Zhang.

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from torch_cluster import fps

from einops import rearrange, repeat

import math

from .utils import PreNorm, Attention, FeedForward, subsample
from .utils import PointEmbed
from .bottleneck import Bottleneck, KLBottleneck, NormalizedBottleneck
from .occupancy_scatter_decoder import OccupancyScatterDecoder


class PointCloudDecoder(nn.Module):
    """FC-only point cloud decoder, following Achlioptas et al. ICML 2018.
    (https://github.com/optas/latent_3d_points)

    Architecture (canonical 'mlp_architecture_ala_iclr_18'):
        latent [B, dim]  →  FC(256) + ReLU  →  FC(256) + ReLU
                         →  FC(num_points * 3)  →  reshape [B, num_points, 3]

    The latent is obtained by global average pooling the VecSet latent tokens.
    No batch norm (matches the canonical decoder_args: b_norm=False).
    """
    def __init__(self, dim: int = 1024, num_points: int = 2048):
        super().__init__()
        self.num_points = num_points
        self.fc = nn.Sequential(
            nn.Linear(dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, num_points * 3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, num_latents, dim]  (VecSet transformer output)
        feat = x.mean(dim=1)              # global avg pool → [B, dim]
        pts = self.fc(feat)               # [B, num_points * 3]
        return pts.view(x.shape[0], self.num_points, 3)


class PointCloudPatchDecoder(nn.Module):
    """Capsule-style point cloud decoder for VecSet latents.

    Each latent vector generates a local surface patch by folding a 2D grid
    through a shared MLP. Self-attention among latents provides global
    coordination, but point generation is per-vector (no cross-attention).

    Based on 3D Point Capsule Networks (Zhao et al., CVPR 2019) / AtlasNet.

    Args:
        latent_dim: Dimension of each latent vector (D). Default: 512
        num_latents: Number of latent vectors (N). Default: 256
        points_per_patch: Points generated per latent (K). Default: 16
        num_self_attn_layers: Self-attention layers before decoding. Default: 2
        num_heads: Attention heads. Default: 8
        mlp_hidden_dims: Hidden dims for the folding MLP. Default: [256, 256, 128]
        output_activation: 'tanh' or 'none'. Default: 'tanh'
        predict_centers: If True, predict a per-latent center offset. Default: False
    """
    def __init__(
        self,
        latent_dim: int = 512,
        num_latents: int = 256,
        points_per_patch: int = 16,
        num_self_attn_layers: int = 2,
        num_heads: int = 8,
        mlp_hidden_dims: list = None,
        output_activation: str = 'tanh',
        predict_centers: bool = False,
        qk_norm: bool = False,
    ):
        super().__init__()
        if mlp_hidden_dims is None:
            mlp_hidden_dims = [256, 256, 128]

        self.num_latents = num_latents
        self.points_per_patch = points_per_patch
        self.predict_centers = predict_centers

        # Fixed uniform 2D grid on [0, 1]^2
        grid_size = int(math.ceil(math.sqrt(points_per_patch)))
        ticks = torch.linspace(0.0, 1.0, grid_size)
        gx, gy = torch.meshgrid(ticks, ticks, indexing='ij')
        grid = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)[:points_per_patch]  # (K, 2)
        self.register_buffer('grid', grid)

        # Self-attention layers (uses the same PreNorm+Attention style as the codebase)
        dim_head = latent_dim // num_heads
        self.self_attn_layers = nn.ModuleList()
        for _ in range(num_self_attn_layers):
            self.self_attn_layers.append(nn.ModuleList([
                PreNorm(latent_dim, Attention(latent_dim, heads=num_heads, dim_head=dim_head, qk_norm=qk_norm)),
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

    def forward(self, latent_set: torch.Tensor) -> torch.Tensor:
        """
        Args:
            latent_set: (B, N, D) tensor of latent vectors
        Returns:
            points: (B, N*K, 3) predicted point cloud
        """
        B, N, D = latent_set.shape

        # Self-attention for global coordination
        x = latent_set
        for self_attn, ff in self.self_attn_layers:
            x = self_attn(x) + x
            x = ff(x) + x

        K = self.points_per_patch

        # Expand latents: (B, N, 1, D) → (B, N, K, D)
        x_exp = x.unsqueeze(2).expand(B, N, K, D)
        # Expand grid:    (K, 2) → (1, 1, K, 2) → (B, N, K, 2)
        g_exp = self.grid.unsqueeze(0).unsqueeze(0).expand(B, N, K, 2)
        # Concat → (B, N, K, D+2), flatten → (B*N*K, D+2)
        inp = torch.cat([x_exp, g_exp], dim=-1).reshape(B * N * K, D + 2)

        # Folding MLP → (B*N*K, 3) → (B, N*K, 3)
        pts = self.folding_mlp(inp).reshape(B, N, K, 3)

        if self.predict_centers:
            centers = self.center_head(x)          # (B, N, 3)
            pts = pts + centers.unsqueeze(2)       # broadcast add per-patch center

        return pts.reshape(B, N * K, 3)

    def get_patch_assignments(self) -> str:
        """Utility: describes the point→patch mapping for visualization/debugging."""
        K = self.points_per_patch
        N = self.num_latents
        return (
            f"Total points: {N * K}, "
            f"Patches: {N}, Points/patch: {K}. "
            f"Point i belongs to patch i // {K}."
        )


class CrossAttentionPCDecoder(nn.Module):
    """Cross-attention point cloud decoder (3DShape2VecSet-style).

    Mirrors the SDF decoder's cross-attention mechanism but outputs (B, N, 3)
    point positions instead of (B, N, 1) SDF values.

    Architecture:
        learned_queries [1, N, dim]  (broadcast to batch)
        → num_layers × { cross-attn(queries, latent_tokens) + self-attn + FF }
        → LayerNorm → Linear(dim, 3) → (B, N, 3)
    """
    def __init__(self, dim: int = 1024, num_points: int = 8192,
                 num_layers: int = 4, dim_head: int = 64):
        super().__init__()
        self.num_points = num_points
        heads = dim // dim_head

        # Learned query tokens
        self.queries = nn.Parameter(torch.randn(1, num_points, dim) * 0.02)

        # Decoder layers: cross-attn → self-attn → feedforward
        self.layers = nn.ModuleList()
        for _ in range(num_layers):
            self.layers.append(nn.ModuleList([
                PreNorm(dim, Attention(dim, dim, heads=heads, dim_head=dim_head)),  # cross
                PreNorm(dim, Attention(dim, heads=heads, dim_head=dim_head)),        # self
                PreNorm(dim, FeedForward(dim)),
            ]))

        self.to_xyz = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, 3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: latent tokens [B, M, dim] from the transformer
        Returns:
            points: [B, num_points, 3]
        """
        B = x.shape[0]
        q = self.queries.expand(B, -1, -1)  # [B, N, dim]

        for cross_attn, self_attn, ff in self.layers:
            q = cross_attn(q, context=x) + q
            q = self_attn(q) + q
            q = ff(q) + q

        return self.to_xyz(q)


class VecSetAutoEncoder(nn.Module):
    def __init__(
        self,
        *,
        depth=24,
        dim=768,
        output_dim=1,
        num_inputs=2048,
        num_latents=1280,
        latent_dim=16,
        dim_head=64,
        query_type='point',
        bottleneck=None,
        bottleneck_args={},
        num_pc_points=8192,
        pc_decoder_type='fc',
        pc_decoder_layers=4,
        use_checkpoint=False,
        occ_decoder_type='none',
        occ_voxel_resolution=64,
        occ_scatter_resolution=16,
        occ_feature_dim=64,
        qk_norm=False,
    ):
        super().__init__()

        queries_dim = dim

        self.use_checkpoint = use_checkpoint
        self.depth = depth

        self.num_inputs = num_inputs
        self.num_latents = num_latents

        self.query_type = query_type
        if query_type == 'point':
            pass
        elif query_type == 'learnable':
            self.latents = nn.Embedding(num_latents, dim)
        else:
            raise NotImplementedError(f'Query type {query_type} not implemented')

        self.cross_attend_blocks = nn.ModuleList([
            PreNorm(dim, Attention(dim, dim, heads = dim // dim_head, dim_head = dim_head, qk_norm = qk_norm)),
            PreNorm(dim, FeedForward(dim))
        ])

        self.point_embed = PointEmbed(dim=dim)

        self.layers = nn.ModuleList([])

        for i in range(depth):
            self.layers.append(nn.ModuleList([
                PreNorm(dim, Attention(dim, heads = dim // dim_head, dim_head = dim_head, qk_norm = qk_norm)),
                PreNorm(dim, FeedForward(dim))
            ]))

        self.decoder_cross_attn = PreNorm(queries_dim, Attention(queries_dim, dim, heads = dim // dim_head, dim_head = dim_head, qk_norm = qk_norm))

        self.to_outputs = nn.Sequential(
            nn.LayerNorm(queries_dim),
            nn.Linear(queries_dim, output_dim)
        )

        nn.init.zeros_(self.to_outputs[1].weight)
        nn.init.zeros_(self.to_outputs[1].bias)

        self.bottleneck = bottleneck(**bottleneck_args)

        if pc_decoder_type == 'cross_attn':
            self.pc_decoder = CrossAttentionPCDecoder(
                dim=dim, num_points=num_pc_points,
                num_layers=pc_decoder_layers, dim_head=dim_head,
            )
        elif pc_decoder_type == 'patch':
            # N*K must equal num_pc_points; derive K from num_latents
            points_per_patch = max(1, num_pc_points // num_latents)
            self.pc_decoder = PointCloudPatchDecoder(
                latent_dim=dim,
                num_latents=num_latents,
                points_per_patch=points_per_patch,
                num_self_attn_layers=pc_decoder_layers,
                num_heads=dim // dim_head,
                qk_norm=qk_norm,
            )
        else:
            self.pc_decoder = PointCloudDecoder(dim=dim, num_points=num_pc_points)

        # Occupancy decoder (scatter variant only — DCGAN/FiLM live on the PointNet AE).
        self.occ_decoder_type = occ_decoder_type
        if occ_decoder_type == 'scatter':
            latent_dim = bottleneck_args.get('latent_dim', dim)
            self.occ_decoder = OccupancyScatterDecoder(
                latent_dim=latent_dim,
                num_latents=num_latents,
                scatter_resolution=occ_scatter_resolution,
                output_resolution=occ_voxel_resolution,
                feature_dim=occ_feature_dim,
            )
        elif occ_decoder_type in (None, 'none'):
            self.occ_decoder = None
        else:
            raise ValueError(f"VecSet AE only supports occ_decoder_type in {{'none','scatter'}}, "
                             f"got {occ_decoder_type!r}")


    def encode(self, pc):
        B, N, _ = pc.shape
        assert N == self.num_inputs

        if self.query_type == 'point':
            sampled_pc = subsample(pc, N, self.num_latents)
            x = self.point_embed(sampled_pc)
            q = sampled_pc
        elif self.query_type == 'learnable':
            x = repeat(self.latents.weight, 'n d -> b n d', b = B)
            q = None

        pc_embeddings = self.point_embed(pc)

        cross_attn, cross_ff = self.cross_attend_blocks

        x = cross_attn(x, context = pc_embeddings, mask = None) + x
        x = cross_ff(x) + x

        bottleneck = self.bottleneck.pre(x)
        # Expose FPS anchor positions in [-1,1]^3 for coordinate-aware decoders
        # (e.g. OccupancyScatterDecoder). None when query_type='learnable'.
        bottleneck['q'] = q
        return bottleneck

    def learn(self, x):

        x = self.bottleneck.post(x)

        if self.query_type == 'learnable':
            x = x + self.latents.weight[None]

        for self_attn, self_ff in self.layers:
            if self.use_checkpoint:
                x = checkpoint(lambda _x: self_attn(_x) + _x, x, use_reentrant=False)
                x = checkpoint(lambda _x: self_ff(_x) + _x, x, use_reentrant=False)
            else:
                x = self_attn(x) + x
                x = self_ff(x) + x

        return x
    
    def decode(self, x, queries):

        queries_embeddings = self.point_embed(queries)
        latents = self.decoder_cross_attn(queries_embeddings, context = x)

        return self.to_outputs(latents)

    def sdf_decoder(self, latent, queries):
        """PointNet-AE-compatible shim: (latent[B,M,dim], queries[B,n,3]) -> [B,n]."""
        return self.decode(latent, queries).squeeze(-1)

    def forward(self, pc, queries=None, block_size=100000, active=None):
        """
        active: iterable of decoder names to run. None runs all available.
                Supported keys: 'sdf', 'pc'. Inactive decoders are skipped.
        """
        if active is None:
            active = {'sdf', 'pc'}
        else:
            active = set(active)

        bottleneck = self.encode(pc)
        x = self.learn(bottleneck['x'])
        # Expose post-learn tokens as 'latent' so cross-decoder / sdf-occ
        # consistency hooks (which expect PointNet-style outputs['latent'])
        # work for VecSet as well.
        result = {**bottleneck, 'latent': x}

        if 'occ' in active and self.occ_decoder is not None:
            q = bottleneck.get('q')
            if q is None:
                raise RuntimeError("Scatter occ decoder requires query_type='point' "
                                   "so FPS anchor positions are available.")
            result['occ'] = self.occ_decoder(bottleneck['x'], q)

        if 'sdf' in active:
            if queries is None:
                raise ValueError("queries must be provided when 'sdf' is active")
            if queries.shape[1] > block_size:
                N = block_size
                os = []
                for block_idx in range(math.ceil(queries.shape[1] / N)):
                    o = self.decode(x, queries[:, block_idx*N:(block_idx+1)*N, :]).squeeze(-1)
                    os.append(o)
                result['o'] = torch.cat(os, dim=1)
            else:
                result['o'] = self.decode(x, queries).squeeze(-1)

        if 'pc' in active:
            result['pc'] = self.pc_decoder(x)

        return result

def create_autoencoder(depth=24, dim=512, M=512, N=2048, query_type='point',
                       bottleneck=None, bottleneck_args={}, num_pc_points=8192,
                       pc_decoder_type='fc', pc_decoder_layers=4,
                       use_checkpoint=False,
                       occ_decoder_type='none',
                       occ_voxel_resolution=64,
                       occ_scatter_resolution=16,
                       occ_feature_dim=64,
                       qk_norm=False):
    model = VecSetAutoEncoder(
        depth=depth, dim=dim, output_dim=1, num_inputs=N,
        num_latents=M, query_type=query_type,
        bottleneck=bottleneck,
        bottleneck_args=bottleneck_args,
        num_pc_points=num_pc_points,
        pc_decoder_type=pc_decoder_type,
        pc_decoder_layers=pc_decoder_layers,
        use_checkpoint=use_checkpoint,
        occ_decoder_type=occ_decoder_type,
        occ_voxel_resolution=occ_voxel_resolution,
        occ_scatter_resolution=occ_scatter_resolution,
        occ_feature_dim=occ_feature_dim,
        qk_norm=qk_norm,
    )
    return model

def learnable_vec1024x16_dim1024_depth24_nb(pc_size=8192, num_pc_points=8192, use_checkpoint=False, **kwargs):
    return create_autoencoder(
        depth=24, dim=1024, M=1024,
        N=pc_size, query_type='learnable',
        bottleneck=NormalizedBottleneck,
        bottleneck_args={'dim': 1024, 'latent_dim': 16},
        num_pc_points=num_pc_points,
        use_checkpoint=use_checkpoint,
    )

def learnable_vec1024x32_dim1024_depth24_nb(pc_size=8192, num_pc_points=8192, use_checkpoint=False, **kwargs):
    return create_autoencoder(
        depth=24, dim=1024, M=1024,
        N=pc_size, query_type='learnable',
        bottleneck=NormalizedBottleneck,
        bottleneck_args={'dim': 1024, 'latent_dim': 32},
        num_pc_points=num_pc_points,
        use_checkpoint=use_checkpoint,
    )

def point_vec1024x16_dim1024_depth24_nb(pc_size=8192, num_pc_points=8192, use_checkpoint=False, **kwargs):
    return create_autoencoder(
        depth=24, dim=1024, M=1024,
        N=pc_size, query_type='point',
        bottleneck=NormalizedBottleneck,
        bottleneck_args={'dim': 1024, 'latent_dim': 16},
        num_pc_points=num_pc_points,
        use_checkpoint=use_checkpoint,
    )

def point_vec1024x32_dim1024_depth24_nb(pc_size=8192, num_pc_points=8192, use_checkpoint=False, **kwargs):
    return create_autoencoder(
        depth=24, dim=1024, M=1024,
        N=pc_size, query_type='point',
        bottleneck=NormalizedBottleneck,
        bottleneck_args={'dim': 1024, 'latent_dim': 32},
        num_pc_points=num_pc_points,
        use_checkpoint=use_checkpoint,
        qk_norm=kwargs.get('qk_norm', False),
    )

def learnable_vec1024_dim1024_depth24(pc_size=8192, num_pc_points=8192, use_checkpoint=False, **kwargs):
    return create_autoencoder(
        depth=24, dim=1024, M=1024,
        N=pc_size, query_type='learnable',
        bottleneck=Bottleneck,
        bottleneck_args={},
        num_pc_points=num_pc_points,
        use_checkpoint=use_checkpoint,
    )

def point_vec1024_dim1024_depth24(pc_size=8192, num_pc_points=8192, use_checkpoint=False, **kwargs):
    return create_autoencoder(
        depth=24, dim=1024, M=1024,
        N=pc_size, query_type='point',
        bottleneck=Bottleneck,
        bottleneck_args={},
        num_pc_points=num_pc_points,
        use_checkpoint=use_checkpoint,
    )

# ── Cross-attention PC decoder variants ──────────────────────────────────────

def learnable_vec1024x16_dim1024_depth24_nb_xattn_pc(pc_size=8192, num_pc_points=8192,
                                                      pc_decoder_layers=4, use_checkpoint=False, **kwargs):
    return create_autoencoder(
        depth=24, dim=1024, M=1024,
        N=pc_size, query_type='learnable',
        bottleneck=NormalizedBottleneck,
        bottleneck_args={'dim': 1024, 'latent_dim': 16},
        num_pc_points=num_pc_points,
        pc_decoder_type='cross_attn',
        pc_decoder_layers=pc_decoder_layers,
        use_checkpoint=use_checkpoint,
    )

def learnable_vec512x16_dim512_depth8_nb_xattn_pc(pc_size=8192, num_pc_points=8192,
                                                    pc_decoder_layers=2, use_checkpoint=False, **kwargs):
    return create_autoencoder(
        depth=8, dim=512, M=512,
        N=pc_size, query_type='learnable',
        bottleneck=NormalizedBottleneck,
        bottleneck_args={'dim': 512, 'latent_dim': 16},
        num_pc_points=num_pc_points,
        pc_decoder_type='cross_attn',
        pc_decoder_layers=pc_decoder_layers,
        use_checkpoint=use_checkpoint,
    )

# ── Patch-based PC decoder variants ─────────────────────────────────────────

# Small: matches learnable_vec512x16_dim512_depth8_nb_xattn_pc sizing
def learnable_vec512x16_dim512_depth8_nb_patch_pc(pc_size=8192, num_pc_points=8192,
                                                    pc_decoder_layers=2, use_checkpoint=False, **kwargs):
    return create_autoencoder(
        depth=8, dim=512, M=512,
        N=pc_size, query_type='learnable',
        bottleneck=NormalizedBottleneck,
        bottleneck_args={'dim': 512, 'latent_dim': 16},
        num_pc_points=num_pc_points,
        pc_decoder_type='patch',
        pc_decoder_layers=pc_decoder_layers,
        use_checkpoint=use_checkpoint,
    )

# Small + FPS queries
def point_vec512x16_dim512_depth8_nb_patch_pc(pc_size=8192, num_pc_points=8192,
                                                pc_decoder_layers=2, use_checkpoint=False, **kwargs):
    return create_autoencoder(
        depth=8, dim=512, M=512,
        N=pc_size, query_type='point',
        bottleneck=NormalizedBottleneck,
        bottleneck_args={'dim': 512, 'latent_dim': 16},
        num_pc_points=num_pc_points,
        pc_decoder_type='patch',
        pc_decoder_layers=pc_decoder_layers,
        use_checkpoint=use_checkpoint,
    )

# Full: matches learnable_vec1024x16_dim1024_depth24_nb_xattn_pc sizing
def learnable_vec1024x16_dim1024_depth24_nb_patch_pc(pc_size=8192, num_pc_points=8192,
                                                       pc_decoder_layers=2, use_checkpoint=False, **kwargs):
    return create_autoencoder(
        depth=24, dim=1024, M=1024,
        N=pc_size, query_type='learnable',
        bottleneck=NormalizedBottleneck,
        bottleneck_args={'dim': 1024, 'latent_dim': 16},
        num_pc_points=num_pc_points,
        pc_decoder_type='patch',
        pc_decoder_layers=pc_decoder_layers,
        use_checkpoint=use_checkpoint,
    )

# Full + FPS queries
def point_vec1024x16_dim1024_depth24_nb_patch_pc(pc_size=8192, num_pc_points=8192,
                                                    pc_decoder_layers=2, use_checkpoint=False, **kwargs):
    return create_autoencoder(
        depth=24, dim=1024, M=1024,
        N=pc_size, query_type='point',
        bottleneck=NormalizedBottleneck,
        bottleneck_args={'dim': 1024, 'latent_dim': 16},
        num_pc_points=num_pc_points,
        pc_decoder_type='patch',
        pc_decoder_layers=pc_decoder_layers,
        use_checkpoint=use_checkpoint,
    )

# Full + FPS queries + latent_dim=32 (matches original VecSetX reference checkpoint)
def point_vec1024x32_dim1024_depth24_nb_patch_pc(pc_size=8192, num_pc_points=8192,
                                                    pc_decoder_layers=2, use_checkpoint=False,
                                                    occ_decoder_type='none',
                                                    voxel_resolution=64,
                                                    occ_scatter_resolution=16,
                                                    occ_feature_dim=64,
                                                    **kwargs):
    return create_autoencoder(
        depth=24, dim=1024, M=1024,
        N=pc_size, query_type='point',
        bottleneck=NormalizedBottleneck,
        bottleneck_args={'dim': 1024, 'latent_dim': 32},
        num_pc_points=num_pc_points,
        pc_decoder_type='patch',
        pc_decoder_layers=pc_decoder_layers,
        use_checkpoint=use_checkpoint,
        occ_decoder_type=occ_decoder_type,
        occ_voxel_resolution=voxel_resolution,
        occ_scatter_resolution=occ_scatter_resolution,
        occ_feature_dim=occ_feature_dim,
        qk_norm=kwargs.get('qk_norm', False),
    )


# ── Chamfer distance ────────────────────────────────────────────────────────

def chamfer_distance(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """Bidirectional Chamfer Distance (L2).

    Tries pytorch3d first; falls back to pure-PyTorch via torch.cdist.

    Args:
        pred: (B, M1, 3) predicted point cloud
        gt:   (B, M2, 3) ground truth point cloud
    Returns:
        loss: scalar, mean over batch
    """
    try:
        from pytorch3d.loss import chamfer_distance as _p3d_cd
        loss, _ = _p3d_cd(pred, gt)
        return loss
    except ImportError:
        pass
    dist = torch.cdist(pred.float(), gt.float())  # (B, M1, M2)
    return dist.min(dim=2)[0].mean() + dist.min(dim=1)[0].mean()


# ── Standalone test ─────────────────────────────────────────────────────────

if __name__ == '__main__':
    print("Testing PointCloudPatchDecoder...")
    B, N, D, K = 2, 256, 512, 16
    decoder = PointCloudPatchDecoder(
        latent_dim=D, num_latents=N, points_per_patch=K,
        num_self_attn_layers=2, num_heads=8,
        predict_centers=True,
    )
    n_params = sum(p.numel() for p in decoder.parameters())
    print(f"  Parameters: {n_params / 1e6:.2f}M")
    print(f"  {decoder.get_patch_assignments()}")

    x = torch.randn(B, N, D)
    out = decoder(x)
    expected = (B, N * K, 3)
    assert out.shape == expected, f"Shape mismatch: {out.shape} != {expected}"
    print(f"  Output shape: {out.shape}  (expected {expected})  OK")

    gt = torch.randn(B, N * K, 3)
    loss = chamfer_distance(out, gt)
    loss.backward()
    print(f"  Chamfer loss: {loss.item():.4f}  backward OK")
    print("All tests passed.")