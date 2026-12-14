# Vendored from autonomousvision/convolutional_occupancy_networks (MIT License).
# Source: https://github.com/autonomousvision/convolutional_occupancy_networks
# File: src/encoder/pointnet.py — only LocalPoolPointnet kept.
import torch
import torch.nn as nn

from .layers import ResnetBlockFC
from .common import (coordinate2index, normalize_coordinate,
                     normalize_3d_coordinate, scatter_max, scatter_mean)
from .unet import UNet


class LocalPoolPointnet(nn.Module):
    """PointNet encoder with local-pool aggregation onto 2D planes (and/or 3D
    grid). Per-plane features are processed by a 2D U-Net.

    Inputs are expected in ConvONet's canonical extent [-0.5, 0.5] (plus
    `padding`). The wrapper around this module rescales [-1, 1] data to the
    expected range before forwarding.
    """

    def __init__(self, c_dim=128, dim=3, hidden_dim=128, scatter_type='max',
                 unet=False, unet_kwargs=None,
                 plane_resolution=None, plane_type=('xz', 'xy', 'yz'),
                 padding=0.1, n_blocks=5):
        super().__init__()
        self.c_dim = c_dim

        self.fc_pos = nn.Linear(dim, 2 * hidden_dim)
        self.blocks = nn.ModuleList([
            ResnetBlockFC(2 * hidden_dim, hidden_dim) for _ in range(n_blocks)
        ])
        self.fc_c = nn.Linear(hidden_dim, c_dim)
        self.actvn = nn.ReLU()
        self.hidden_dim = hidden_dim

        self.unet = UNet(c_dim, in_channels=c_dim, **unet_kwargs) if unet else None
        self.reso_plane = plane_resolution
        self.plane_type = list(plane_type)
        self.padding = padding

        if scatter_type == 'max':
            self.scatter = scatter_max
        elif scatter_type == 'mean':
            self.scatter = scatter_mean
        else:
            raise ValueError('incorrect scatter type')

    def generate_plane_features(self, p, c, plane='xz'):
        xy = normalize_coordinate(p.clone(), plane=plane, padding=self.padding)
        index = coordinate2index(xy, self.reso_plane)

        fea_plane = c.new_zeros(p.size(0), self.c_dim, self.reso_plane ** 2)
        c_p = c.permute(0, 2, 1)
        fea_plane = scatter_mean(c_p, index, out=fea_plane)
        fea_plane = fea_plane.reshape(p.size(0), self.c_dim, self.reso_plane, self.reso_plane)

        if self.unet is not None:
            fea_plane = self.unet(fea_plane)
        return fea_plane

    def pool_local(self, xy, index, c):
        bs, fea_dim = c.size(0), c.size(2)

        c_out = 0
        for key in xy.keys():
            fea = self.scatter(c.permute(0, 2, 1), index[key], dim_size=self.reso_plane ** 2)
            if self.scatter == scatter_max:
                fea = fea[0]
            fea = fea.gather(dim=2, index=index[key].expand(-1, fea_dim, -1))
            c_out = c_out + fea
        return c_out.permute(0, 2, 1)

    def forward(self, p):
        coord, index = {}, {}
        for plane in ('xz', 'xy', 'yz'):
            if plane in self.plane_type:
                coord[plane] = normalize_coordinate(p.clone(), plane=plane, padding=self.padding)
                index[plane] = coordinate2index(coord[plane], self.reso_plane)

        net = self.fc_pos(p)
        net = self.blocks[0](net)
        for block in self.blocks[1:]:
            pooled = self.pool_local(coord, index, net)
            net = torch.cat([net, pooled], dim=2)
            net = block(net)

        c = self.fc_c(net)

        fea = {}
        for plane in ('xz', 'xy', 'yz'):
            if plane in self.plane_type:
                fea[plane] = self.generate_plane_features(p, c, plane=plane)
        return fea
