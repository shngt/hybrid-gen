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
            PreNorm(dim, Attention(dim, dim, heads = dim // dim_head, dim_head = dim_head)),
            PreNorm(dim, FeedForward(dim))
        ])

        self.point_embed = PointEmbed(dim=dim)

        self.layers = nn.ModuleList([])

        for i in range(depth):
            self.layers.append(nn.ModuleList([
                PreNorm(dim, Attention(dim, heads = dim // dim_head, dim_head = dim_head)),
                PreNorm(dim, FeedForward(dim))
            ]))

        self.decoder_cross_attn = PreNorm(queries_dim, Attention(queries_dim, dim, heads = dim // dim_head, dim_head = dim_head))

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
        else:
            self.pc_decoder = PointCloudDecoder(dim=dim, num_points=num_pc_points)


    def encode(self, pc):
        B, N, _ = pc.shape
        assert N == self.num_inputs
        
        if self.query_type == 'point':
            sampled_pc = subsample(pc, N, self.num_latents)
            x = self.point_embed(sampled_pc)
        elif self.query_type == 'learnable':
            x = repeat(self.latents.weight, 'n d -> b n d', b = B)
            
        pc_embeddings = self.point_embed(pc)

        cross_attn, cross_ff = self.cross_attend_blocks

        x = cross_attn(x, context = pc_embeddings, mask = None) + x
        x = cross_ff(x) + x

        bottleneck = self.bottleneck.pre(x)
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

    def forward(self, pc, queries, block_size=100000):
        bottleneck = self.encode(pc)
        x = self.learn(bottleneck['x'])

        if queries.shape[1] > block_size:
            N = block_size
            os = []
            for block_idx in range(math.ceil(queries.shape[1] / N)):
                o = self.decode(x, queries[:, block_idx*N:(block_idx+1)*N, :]).squeeze(-1)
                os.append(o)
            o = torch.cat(os, dim=1)
        else:
            o = self.decode(x, queries).squeeze(-1)

        pc_pred = self.pc_decoder(x)   # [B, num_pc_points, 3]

        return {'o': o, 'pc': pc_pred, **bottleneck}

def create_autoencoder(depth=24, dim=512, M=512, N=2048, query_type='point',
                       bottleneck=None, bottleneck_args={}, num_pc_points=8192,
                       pc_decoder_type='fc', pc_decoder_layers=4,
                       use_checkpoint=False):
    model = VecSetAutoEncoder(
        depth=depth, dim=dim, output_dim=1, num_inputs=N,
        num_latents=M, query_type=query_type,
        bottleneck=bottleneck,
        bottleneck_args=bottleneck_args,
        num_pc_points=num_pc_points,
        pc_decoder_type=pc_decoder_type,
        pc_decoder_layers=pc_decoder_layers,
        use_checkpoint=use_checkpoint,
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