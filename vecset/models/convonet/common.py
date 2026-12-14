# Vendored from autonomousvision/convolutional_occupancy_networks (MIT License).
# Source: https://github.com/autonomousvision/convolutional_occupancy_networks
# File: src/common.py — only the helpers used by LocalPoolPointnet / LocalDecoder
# are kept; rest of the upstream module is omitted.
#
# torch_scatter native fallback added: scatter_max / scatter_mean re-implemented
# with torch.scatter_reduce_ so the vendored code runs without the optional
# torch_scatter package. API matches torch_scatter (scatter_max returns
# (values, argmax)) for drop-in compatibility with the upstream encoder.
import torch


def normalize_coordinate(p, padding=0.1, plane='xz'):
    """Normalize coordinate to [0, 1] for unit cube experiments.

    Expects p in [-0.5, 0.5] (plus padding); divides by (1 + padding) and
    shifts by 0.5. ConvONet's canonical extent is [-0.55, 0.55] (padding=0.1).
    Our pipeline rescales [-1, 1] → [-0.5, 0.5] before calling this.
    """
    if plane == 'xz':
        xy = p[:, :, [0, 2]]
    elif plane == 'xy':
        xy = p[:, :, [0, 1]]
    else:
        xy = p[:, :, [1, 2]]

    xy_new = xy / (1 + padding + 1e-5)
    xy_new = xy_new + 0.5

    if xy_new.max() >= 1:
        xy_new[xy_new >= 1] = 1 - 1e-5
    if xy_new.min() < 0:
        xy_new[xy_new < 0] = 0.0
    return xy_new


def normalize_3d_coordinate(p, padding=0.1):
    """Normalize coordinate to [0, 1] for unit cube experiments (3D)."""
    p_nor = p / (1 + padding + 1e-4)
    p_nor = p_nor + 0.5
    if p_nor.max() >= 1:
        p_nor[p_nor >= 1] = 1 - 1e-4
    if p_nor.min() < 0:
        p_nor[p_nor < 0] = 0.0
    return p_nor


def coordinate2index(x, reso, coord_type='2d'):
    """Convert normalized [0, 1] coordinate to flat 2D/3D voxel index."""
    x = (x * reso).long()
    if coord_type == '2d':
        index = x[:, :, 0] + reso * x[:, :, 1]
    elif coord_type == '3d':
        index = x[:, :, 0] + reso * (x[:, :, 1] + reso * x[:, :, 2])
    else:
        raise ValueError(coord_type)
    index = index[:, None, :]
    return index


# ── torch_scatter native fallback ────────────────────────────────────────────
# torch_scatter is an optional dep upstream. We implement the two reductions
# the vendored encoder uses (max, mean) using torch.scatter_reduce_, which is
# native in PyTorch >= 1.12 and was made stable around 2.0.

def _scatter_reduce(src, index, dim, dim_size, reduce):
    # src:   (B, C, T)  — values to scatter
    # index: (B, 1, T)  — flat indices into the spatial axis (already built)
    # dim:   the scatter axis (typically 2)
    # dim_size: size of output along scatter axis (e.g. R**2 or R**3)
    # reduce: 'amax' or 'mean'
    out_shape = list(src.shape)
    out_shape[dim] = dim_size
    out = src.new_zeros(out_shape) if reduce == 'mean' \
        else src.new_full(out_shape, float('-inf'))
    idx_expand = index.expand_as(src)
    out.scatter_reduce_(dim, idx_expand, src, reduce=reduce, include_self=False)
    if reduce == 'amax':
        # match torch_scatter: empty cells = 0, not -inf
        out = torch.where(out == float('-inf'), torch.zeros_like(out), out)
    return out


def scatter_mean(src, index, dim=-1, out=None, dim_size=None):
    """Drop-in replacement for torch_scatter.scatter_mean.

    Supports the exact call patterns used by LocalPoolPointnet:
        - scatter_mean(c, index, out=fea_plane)
        - scatter_mean(c.permute(0, 2, 1), index['xz'])
    """
    if dim_size is None and out is not None:
        dim_size = out.size(dim)
    if dim_size is None:
        dim_size = int(index.max().item()) + 1
    res = _scatter_reduce(src, index, dim, dim_size, 'mean')
    if out is not None:
        out.copy_(res)
        return out
    return res


def scatter_max(src, index, dim=-1, dim_size=None):
    """Drop-in replacement for torch_scatter.scatter_max.

    Returns (values, argmax) — argmax is unused by the encoder so we return a
    zero tensor with the right shape rather than computing it.
    """
    if dim_size is None:
        dim_size = int(index.max().item()) + 1
    values = _scatter_reduce(src, index, dim, dim_size, 'amax')
    argmax = torch.zeros_like(values, dtype=torch.long)
    return values, argmax
