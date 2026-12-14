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
from .patch_decoder import PointCloudPatchDecoder


class Decoder(nn.Module):
    """Single decoder head: cross-attends query embeddings against latents, projects to output_dim."""
    def __init__(self, queries_dim, context_dim, output_dim, heads, dim_head):
        super().__init__()
        self.cross_attn = PreNorm(queries_dim, Attention(queries_dim, context_dim, heads=heads, dim_head=dim_head))
        self.to_outputs = nn.Sequential(
            nn.LayerNorm(queries_dim),
            nn.Linear(queries_dim, output_dim)
        )
        nn.init.zeros_(self.to_outputs[1].weight)
        nn.init.zeros_(self.to_outputs[1].bias)

    def forward(self, queries_embeddings, context):
        latents = self.cross_attn(queries_embeddings, context=context)
        return self.to_outputs(latents)


class VecSetAutoEncoder(nn.Module):
    def __init__(
        self,
        *,
        depth=24,
        dim=768,
        num_inputs=2048,
        num_latents=1280,
        latent_dim=16,
        dim_head=64,
        query_type='point',
        bottleneck=None,
        bottleneck_args={},
        decoders={'sdf': 1},
        patch_decoder=None,
    ):
        super().__init__()

        queries_dim = dim
        self.use_checkpoint = False   # set post-construction; trades ~30% step time for activation memory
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
            PreNorm(dim, Attention(dim, dim, heads=dim // dim_head, dim_head=dim_head)),
            PreNorm(dim, FeedForward(dim))
        ])

        self.point_embed = PointEmbed(dim=dim)

        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                PreNorm(dim, Attention(dim, heads=dim // dim_head, dim_head=dim_head)),
                PreNorm(dim, FeedForward(dim))
            ]))

        # Query-based decoder heads (sdf, displacement pc, etc.)
        self.decoders = nn.ModuleDict({
            name: Decoder(queries_dim, dim, out_dim, heads=dim // dim_head, dim_head=dim_head)
            for name, out_dim in decoders.items()
        })

        # Optional capsule/patch decoder (no query points needed)
        self.patch_decoder = patch_decoder

        self.bottleneck = bottleneck(**bottleneck_args)

    def encode(self, pc):
        B, N, _ = pc.shape
        assert N == self.num_inputs

        if self.query_type == 'point':
            sampled_pc = subsample(pc, N, self.num_latents)
            x = self.point_embed(sampled_pc)
        elif self.query_type == 'learnable':
            x = repeat(self.latents.weight, 'n d -> b n d', b=B)

        pc_embeddings = self.point_embed(pc)
        cross_attn, cross_ff = self.cross_attend_blocks
        x = cross_attn(x, context=pc_embeddings, mask=None) + x
        x = cross_ff(x) + x

        return self.bottleneck.pre(x)

    def learn(self, x):
        x = self.bottleneck.post(x)
        if self.query_type == 'learnable':
            x = x + self.latents.weight[None]
        for self_attn, self_ff in self.layers:
            if self.use_checkpoint and self.training:
                x = checkpoint(lambda _x, _f=self_attn: _f(_x) + _x, x, use_reentrant=False)
                x = checkpoint(lambda _x, _f=self_ff:   _f(_x) + _x, x, use_reentrant=False)
            else:
                x = self_attn(x) + x
                x = self_ff(x) + x
        return x

    def decode(self, decoder_name, x, queries):
        """Run a single named decoder on arbitrary query points.

        Returns [B, N, output_dim] — no squeeze, so scalar and vector heads are uniform.
        Call this directly (with a retained x) for the consistency loss.
        """
        queries_embeddings = self.point_embed(queries)
        return self.decoders[decoder_name](queries_embeddings, x)

    def forward(self, pc, queries=None, decoder_names=None, block_size=100000):
        """Run encoder + backbone + requested decoders.

        queries is optional when all requested decoders are 'patch'.

        Returns:
            outputs: dict[name -> Tensor]
                'patch' -> [B, N*K, 3]
                others  -> [B, N_queries, output_dim]
            x: processed latents [B, M, dim]
            + any extra keys from the bottleneck (e.g. 'kl')
        """
        bottleneck = self.encode(pc)
        x = self.learn(bottleneck['x'])

        names = decoder_names if decoder_names is not None else list(self.decoders.keys())

        outputs = {}
        for name in names:
            if name == 'patch':
                outputs[name] = self.patch_decoder(x)
            else:
                if queries is None:
                    raise ValueError(f"queries is required for decoder '{name}'")
                if queries.shape[1] > block_size:
                    chunks = []
                    for i in range(math.ceil(queries.shape[1] / block_size)):
                        chunk = self.decode(name, x, queries[:, i * block_size:(i + 1) * block_size])
                        chunks.append(chunk)
                    outputs[name] = torch.cat(chunks, dim=1)
                else:
                    outputs[name] = self.decode(name, x, queries)

        extra = {k: v for k, v in bottleneck.items() if k != 'x'}
        return {'outputs': outputs, 'x': x, **extra}


# ---------------------------------------------------------------------------
# Factory helpers
# ---------------------------------------------------------------------------

def create_autoencoder(depth=24, dim=512, M=512, N=2048, query_type='point',
                       bottleneck=None, bottleneck_args={}, decoders={'sdf': 1},
                       patch_decoder=None):
    return VecSetAutoEncoder(
        depth=depth, dim=dim, num_inputs=N, num_latents=M,
        query_type=query_type, bottleneck=bottleneck,
        bottleneck_args=bottleneck_args, decoders=decoders,
        patch_decoder=patch_decoder,
    )


# ---- SDF-only models -------------------------------------------------------

def learnable_vec1024x16_dim1024_depth24_nb(pc_size=8192):
    return create_autoencoder(
        depth=24, dim=1024, M=1024, N=pc_size, query_type='learnable',
        bottleneck=NormalizedBottleneck, bottleneck_args={'dim': 1024, 'latent_dim': 16},
        decoders={'sdf': 1},
    )

def learnable_vec1024x32_dim1024_depth24_nb(pc_size=8192):
    return create_autoencoder(
        depth=24, dim=1024, M=1024, N=pc_size, query_type='learnable',
        bottleneck=NormalizedBottleneck, bottleneck_args={'dim': 1024, 'latent_dim': 32},
        decoders={'sdf': 1},
    )

def point_vec1024x16_dim1024_depth24_nb(pc_size=8192):
    return create_autoencoder(
        depth=24, dim=1024, M=1024, N=pc_size, query_type='point',
        bottleneck=NormalizedBottleneck, bottleneck_args={'dim': 1024, 'latent_dim': 16},
        decoders={'sdf': 1},
    )

def point_vec1024x32_dim1024_depth24_nb(pc_size=8192):
    return create_autoencoder(
        depth=24, dim=1024, M=1024, N=pc_size, query_type='point',
        bottleneck=NormalizedBottleneck, bottleneck_args={'dim': 1024, 'latent_dim': 32},
        decoders={'sdf': 1},
    )

def learnable_vec1024_dim1024_depth24(pc_size=8192):
    return create_autoencoder(
        depth=24, dim=1024, M=1024, N=pc_size, query_type='learnable',
        bottleneck=Bottleneck, bottleneck_args={},
        decoders={'sdf': 1},
    )

def point_vec1024_dim1024_depth24(pc_size=8192):
    return create_autoencoder(
        depth=24, dim=1024, M=1024, N=pc_size, query_type='point',
        bottleneck=Bottleneck, bottleneck_args={},
        decoders={'sdf': 1},
    )


# ---- PC-only models --------------------------------------------------------

def learnable_vec1024x16_dim1024_depth24_nb_pc(pc_size=8192):
    return create_autoencoder(
        depth=24, dim=1024, M=1024, N=pc_size, query_type='learnable',
        bottleneck=NormalizedBottleneck, bottleneck_args={'dim': 1024, 'latent_dim': 16},
        decoders={'pc': 3},
    )

def learnable_vec1024x32_dim1024_depth24_nb_pc(pc_size=8192):
    return create_autoencoder(
        depth=24, dim=1024, M=1024, N=pc_size, query_type='learnable',
        bottleneck=NormalizedBottleneck, bottleneck_args={'dim': 1024, 'latent_dim': 32},
        decoders={'pc': 3},
    )

def point_vec1024x16_dim1024_depth24_nb_pc(pc_size=8192):
    return create_autoencoder(
        depth=24, dim=1024, M=1024, N=pc_size, query_type='point',
        bottleneck=NormalizedBottleneck, bottleneck_args={'dim': 1024, 'latent_dim': 16},
        decoders={'pc': 3},
    )

def point_vec1024x32_dim1024_depth24_nb_pc(pc_size=8192):
    return create_autoencoder(
        depth=24, dim=1024, M=1024, N=pc_size, query_type='point',
        bottleneck=NormalizedBottleneck, bottleneck_args={'dim': 1024, 'latent_dim': 32},
        decoders={'pc': 3},
    )


# ---- Joint models (SDF + patch) --------------------------------------------

def learnable_vec1024x16_dim1024_depth24_nb_joint(pc_size=8192):
    return create_autoencoder(
        depth=24, dim=1024, M=1024, N=pc_size, query_type='learnable',
        bottleneck=NormalizedBottleneck, bottleneck_args={'dim': 1024, 'latent_dim': 16},
        decoders={'sdf': 1},
        patch_decoder=_make_patch_decoder(dim=1024, num_latents=1024),
    )

def learnable_vec1024x32_dim1024_depth24_nb_joint(pc_size=8192):
    return create_autoencoder(
        depth=24, dim=1024, M=1024, N=pc_size, query_type='learnable',
        bottleneck=NormalizedBottleneck, bottleneck_args={'dim': 1024, 'latent_dim': 32},
        decoders={'sdf': 1},
        patch_decoder=_make_patch_decoder(dim=1024, num_latents=1024),
    )

def point_vec1024x16_dim1024_depth24_nb_joint(pc_size=8192):
    return create_autoencoder(
        depth=24, dim=1024, M=1024, N=pc_size, query_type='point',
        bottleneck=NormalizedBottleneck, bottleneck_args={'dim': 1024, 'latent_dim': 16},
        decoders={'sdf': 1},
        patch_decoder=_make_patch_decoder(dim=1024, num_latents=1024),
    )

def point_vec1024x32_dim1024_depth24_nb_joint(pc_size=8192):
    return create_autoencoder(
        depth=24, dim=1024, M=1024, N=pc_size, query_type='point',
        bottleneck=NormalizedBottleneck, bottleneck_args={'dim': 1024, 'latent_dim': 32},
        decoders={'sdf': 1},
        patch_decoder=_make_patch_decoder(dim=1024, num_latents=1024),
    )


# ---- Joint SDF + GLOBAL-pc (cross-attn displacement, NOT patch) -------------
# Both heads are cross-attention over the latent set -> same global inductive bias,
# so the shared latent isn't asked to be a local atlas (patch) and a global field
# (sdf) at once. This is the decisive test vs the _nb_joint (sdf+patch) model.
def point_vec1024x32_dim1024_depth24_nb_joint_pc(pc_size=8192):
    return create_autoencoder(
        depth=24, dim=1024, M=1024, N=pc_size, query_type='point',
        bottleneck=NormalizedBottleneck, bottleneck_args={'dim': 1024, 'latent_dim': 32},
        decoders={'sdf': 1, 'pc': 3},
    )

# latent_dim=64 variants -- capacity-scaling test for the convergence-time competition.
# Only the bottleneck latent_dim changes (32 -> 64); everything else identical.
def point_vec1024x64_dim1024_depth24_nb(pc_size=8192):
    return create_autoencoder(
        depth=24, dim=1024, M=1024, N=pc_size, query_type='point',
        bottleneck=NormalizedBottleneck, bottleneck_args={'dim': 1024, 'latent_dim': 64},
        decoders={'sdf': 1},
    )

def point_vec1024x64_dim1024_depth24_nb_joint_pc(pc_size=8192):
    return create_autoencoder(
        depth=24, dim=1024, M=1024, N=pc_size, query_type='point',
        bottleneck=NormalizedBottleneck, bottleneck_args={'dim': 1024, 'latent_dim': 64},
        decoders={'sdf': 1, 'pc': 3},
    )

# M=2048 variants -- cleaner capacity axis (number of latent tokens, not per-token
# compression). Only M changes (1024 -> 2048); latent_dim stays 32.
def point_vec2048x32_dim1024_depth24_nb(pc_size=8192):
    return create_autoencoder(
        depth=24, dim=1024, M=2048, N=pc_size, query_type='point',
        bottleneck=NormalizedBottleneck, bottleneck_args={'dim': 1024, 'latent_dim': 32},
        decoders={'sdf': 1},
    )

def point_vec2048x32_dim1024_depth24_nb_joint_pc(pc_size=8192):
    return create_autoencoder(
        depth=24, dim=1024, M=2048, N=pc_size, query_type='point',
        bottleneck=NormalizedBottleneck, bottleneck_args={'dim': 1024, 'latent_dim': 32},
        decoders={'sdf': 1, 'pc': 3},
    )


# ---- Patch (capsule/AtlasNet) models ---------------------------------------

def _make_patch_decoder(dim, num_latents, points_per_patch=16):
    return PointCloudPatchDecoder(
        latent_dim=dim,
        num_latents=num_latents,
        points_per_patch=points_per_patch,
        num_self_attn_layers=2,
        num_heads=8,
        mlp_hidden_dims=[512, 512, 256],
        output_activation='tanh',
        predict_centers=False,
    )

def learnable_vec1024x16_dim1024_depth24_nb_patch(pc_size=8192):
    return create_autoencoder(
        depth=24, dim=1024, M=1024, N=pc_size, query_type='learnable',
        bottleneck=NormalizedBottleneck, bottleneck_args={'dim': 1024, 'latent_dim': 16},
        decoders={},
        patch_decoder=_make_patch_decoder(dim=1024, num_latents=1024),
    )

def learnable_vec1024x32_dim1024_depth24_nb_patch(pc_size=8192):
    return create_autoencoder(
        depth=24, dim=1024, M=1024, N=pc_size, query_type='learnable',
        bottleneck=NormalizedBottleneck, bottleneck_args={'dim': 1024, 'latent_dim': 32},
        decoders={},
        patch_decoder=_make_patch_decoder(dim=1024, num_latents=1024),
    )

def point_vec1024x16_dim1024_depth24_nb_patch(pc_size=8192):
    return create_autoencoder(
        depth=24, dim=1024, M=1024, N=pc_size, query_type='point',
        bottleneck=NormalizedBottleneck, bottleneck_args={'dim': 1024, 'latent_dim': 16},
        decoders={},
        patch_decoder=_make_patch_decoder(dim=1024, num_latents=1024),
    )

def point_vec1024x32_dim1024_depth24_nb_patch(pc_size=8192):
    return create_autoencoder(
        depth=24, dim=1024, M=1024, N=pc_size, query_type='point',
        bottleneck=NormalizedBottleneck, bottleneck_args={'dim': 1024, 'latent_dim': 32},
        decoders={},
        patch_decoder=_make_patch_decoder(dim=1024, num_latents=1024),
    )


# ---------------------------------------------------------------------------
# Compatibility helper for original-repo checkpoints
# ---------------------------------------------------------------------------

def remap_orig_state_dict(state_dict: dict, decoder_name: str = 'sdf') -> dict:
    """Remap original VecSet checkpoint keys to the current ModuleDict layout.

    Original repo stored the decoder directly on the model:
        decoder_cross_attn.*  →  decoders.<name>.cross_attn.*
        to_outputs.*          →  decoders.<name>.to_outputs.*
    """
    remapped = {}
    for k, v in state_dict.items():
        if k.startswith('decoder_cross_attn.'):
            k = k.replace('decoder_cross_attn.', f'decoders.{decoder_name}.cross_attn.')
        elif k.startswith('to_outputs.'):
            k = k.replace('to_outputs.', f'decoders.{decoder_name}.to_outputs.')
        remapped[k] = v
    return remapped
