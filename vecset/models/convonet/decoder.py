# Vendored from autonomousvision/convolutional_occupancy_networks (MIT License).
# Source: https://github.com/autonomousvision/convolutional_occupancy_networks
# File: src/conv_onet/models/decoder.py — only LocalDecoder kept.
import torch.nn as nn
import torch.nn.functional as F

from .layers import ResnetBlockFC
from .common import normalize_coordinate


class LocalDecoder(nn.Module):
    """Per-point MLP decoder that samples per-plane features at query points.

    The plane features (one (B, C, R, R) tensor per plane) are sampled by
    bilinear `grid_sample`, **summed across the three planes**, and fed into a
    5-block ResNet MLP that also takes the query xyz as input.

    Inputs are expected in [-0.5, 0.5] (plus padding); the wrapper rescales.
    """

    def __init__(self, dim=3, c_dim=128, hidden_size=256, n_blocks=5,
                 leaky=False, sample_mode='bilinear', padding=0.1):
        super().__init__()
        self.c_dim = c_dim
        self.n_blocks = n_blocks

        if c_dim != 0:
            self.fc_c = nn.ModuleList([
                nn.Linear(c_dim, hidden_size) for _ in range(n_blocks)
            ])

        self.fc_p = nn.Linear(dim, hidden_size)
        self.blocks = nn.ModuleList([
            ResnetBlockFC(hidden_size) for _ in range(n_blocks)
        ])
        self.fc_out = nn.Linear(hidden_size, 1)

        self.actvn = F.relu if not leaky else (lambda x: F.leaky_relu(x, 0.2))
        self.sample_mode = sample_mode
        self.padding = padding

    def sample_plane_feature(self, p, c, plane='xz'):
        xy = normalize_coordinate(p.clone(), plane=plane, padding=self.padding)
        xy = xy[:, :, None].float()
        vgrid = 2.0 * xy - 1.0  # to (-1, 1) for grid_sample
        c = F.grid_sample(c, vgrid, padding_mode='border',
                          align_corners=True, mode=self.sample_mode).squeeze(-1)
        return c

    def forward(self, p, c_plane, **kwargs):
        if self.c_dim != 0:
            plane_type = list(c_plane.keys())
            c = 0
            if 'xz' in plane_type:
                c = c + self.sample_plane_feature(p, c_plane['xz'], plane='xz')
            if 'xy' in plane_type:
                c = c + self.sample_plane_feature(p, c_plane['xy'], plane='xy')
            if 'yz' in plane_type:
                c = c + self.sample_plane_feature(p, c_plane['yz'], plane='yz')
            c = c.transpose(1, 2)

        p = p.float()
        net = self.fc_p(p)
        for i in range(self.n_blocks):
            if self.c_dim != 0:
                net = net + self.fc_c[i](c)
            net = self.blocks[i](net)

        out = self.fc_out(self.actvn(net))
        return out.squeeze(-1)
