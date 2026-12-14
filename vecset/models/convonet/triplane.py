# Wrapper module: pairs ConvONet's LocalPoolPointnet (tri-plane) with the
# LocalDecoder. Acts as a parallel decoder branch alongside our existing
# SDF / PC / Occ heads — see CLAUDE.md "ConvONet integration" section.
#
# Coordinate convention: our pipeline uses [-1, 1]. ConvONet's reference
# implementation expects [-0.5, 0.5] (plus padding). We rescale at the
# boundary by multiplying inputs / queries by `coord_scale` (default 0.5).
# The vendored modules are kept untouched.
import torch
import torch.nn as nn

from .encoder import LocalPoolPointnet
from .decoder import LocalDecoder


class ConvONetTriplane(nn.Module):
    """Standalone ConvONet tri-plane occupancy head.

    Forward returns occupancy logits at supplied query points.

    Args:
        c_dim: per-plane feature channels (default 32, repo default).
        plane_resolution: spatial resolution of each plane (default 64).
        encoder_hidden_dim: hidden width of the PointNet ResNet blocks.
        encoder_n_blocks: PointNet ResNet blocks (default 5, repo default).
        unet_depth: 2D U-Net depth (default 4, repo default).
        unet_start_filts: U-Net base channel count (default 32, repo default).
        unet_merge_mode: 'concat' (repo default) or 'add'.
        decoder_hidden_size: width of LocalDecoder MLP (default 32).
        decoder_n_blocks: ResNet blocks in LocalDecoder (default 5).
        decoder_sample_mode: 'bilinear' or 'nearest' (default bilinear).
        padding: ConvONet's padding param (default 0.1).
        coord_scale: multiply input coords by this before feeding the vendored
            modules. Our data is in [-1, 1] and ConvONet expects [-0.5, 0.5],
            so coord_scale=0.5 is the default. Set 1.0 if your data is already
            in [-0.5, 0.5].
        scatter_type: 'max' (repo default) or 'mean'.
    """

    def __init__(self,
                 c_dim=32,
                 plane_resolution=64,
                 encoder_hidden_dim=32,
                 encoder_n_blocks=5,
                 unet_depth=4,
                 unet_start_filts=32,
                 unet_merge_mode='concat',
                 decoder_hidden_size=32,
                 decoder_n_blocks=5,
                 decoder_sample_mode='bilinear',
                 padding=0.1,
                 coord_scale=0.5,
                 scatter_type='max'):
        super().__init__()
        unet_kwargs = dict(depth=unet_depth, merge_mode=unet_merge_mode,
                           start_filts=unet_start_filts)
        self.encoder = LocalPoolPointnet(
            c_dim=c_dim, dim=3, hidden_dim=encoder_hidden_dim,
            scatter_type=scatter_type,
            unet=True, unet_kwargs=unet_kwargs,
            plane_resolution=plane_resolution,
            plane_type=('xz', 'xy', 'yz'),
            padding=padding, n_blocks=encoder_n_blocks,
        )
        self.decoder = LocalDecoder(
            dim=3, c_dim=c_dim, hidden_size=decoder_hidden_size,
            n_blocks=decoder_n_blocks, sample_mode=decoder_sample_mode,
            padding=padding,
        )
        self.coord_scale = coord_scale
        self.padding = padding

    def encode(self, inputs):
        """inputs: (B, N, 3) in [-1, 1] → tri-plane feature dict."""
        return self.encoder(inputs * self.coord_scale)

    def decode(self, query_points, planes):
        """query_points: (B, M, 3) in [-1, 1] → occ logits (B, M)."""
        return self.decoder(query_points * self.coord_scale, planes)

    def forward(self, inputs, query_points):
        planes = self.encode(inputs)
        return self.decode(query_points, planes)
