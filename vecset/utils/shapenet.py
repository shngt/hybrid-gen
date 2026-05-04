"""ShapeNet dataset for VecSetX — same .npz format as Objaverse."""

import os
import csv

import numpy as np
import torch
from torch.utils import data
from scipy.ndimage import map_coordinates


class ShapeNet(data.Dataset):
    def __init__(
        self,
        split,
        transform=None,
        sdf_sampling=True,
        sdf_size=4096,
        surface_sampling=True,
        surface_size=2048,
        gt_pc_size=8192,
        dataset_folder='/tmp/shapenet_npz',
        csv_path=None,
        augment=True,
        occ_resolution=0,
        categories=None,
        # ── ConvONet on-the-fly query-point sampling ─────────────────────────
        # When `convonet_mode=True`, __getitem__ appends three more tensors:
        #   convonet_inputs       (Nin, 3)   — surface points + Gaussian noise
        #   convonet_query_points (Nq, 3)    — uniform in [-extent, extent]^3
        #   convonet_occ_labels   (Nq,)      — sign of trilinear-interp sdf_grid_64
        # Labels are derived from `sdf_grid_64` via trilinear interpolation
        # (NOT from a watertight mesh) — known source of label noise near the
        # surface, since interpolating across the sign boundary blurs labels.
        # See CLAUDE.md "ConvONet integration" for the trade-off.
        convonet_mode=False,
        convonet_n_input=3000,
        convonet_input_noise=0.005,
        convonet_n_query=2048,
        convonet_query_extent=1.0,
    ):
        self.surface_size = surface_size
        self.gt_pc_size = gt_pc_size
        self.transform = transform
        self.sdf_sampling = sdf_sampling
        self.sdf_size = sdf_size
        self.split = split
        self.surface_sampling = surface_sampling
        self.npz_folder = dataset_folder
        self.augment = augment
        self.occ_resolution = occ_resolution
        self.occ_key = f'occ_grid_{occ_resolution}' if occ_resolution > 0 else None
        self.sdf_grid_key = f'sdf_grid_{occ_resolution}' if occ_resolution > 0 else None

        self.convonet_mode = convonet_mode
        self.convonet_n_input = convonet_n_input
        self.convonet_input_noise = convonet_input_noise
        self.convonet_n_query = convonet_n_query
        self.convonet_query_extent = convonet_query_extent
        # ConvONet labels come from trilinear-interp of sdf_grid_R; force-load
        # sdf_grid_64 if the user enables convonet_mode but didn't request it
        # via occ_resolution.
        if self.convonet_mode and self.sdf_grid_key is None:
            self.sdf_grid_key = 'sdf_grid_64'

        if csv_path is None:
            csv_path = os.path.join(dataset_folder, f'shapenet_{split}.csv')

        # Optional synset-ID filter. Accepts None (all), a single string, or a list.
        allowed = None
        if categories is not None:
            allowed = {categories} if isinstance(categories, str) else set(categories)
        self.categories = allowed

        with open(csv_path, newline='') as f:
            reader = csv.reader(f)
            self.models = [
                (os.path.join(self.npz_folder, row[0], row[1] + '.npz'), row[2])
                for row in reader
                if allowed is None or row[0] in allowed
            ]

    def __len__(self):
        return len(self.models)

    def __getitem__(self, idx):
        return self._load_item(idx)

    def _load_item(self, idx):
        npz_path, label = self.models[idx]
        with np.load(npz_path) as d:
            vol_points       = d['vol_points']
            vol_sdf          = d['vol_sdf']
            near_points      = d['near_points']
            near_sdf         = d['near_sdf']
            surface          = d['surface_points']
            surface_normals  = d['surface_normals']
            occ_grid         = d[self.occ_key] if self.occ_key and self.occ_key in d.files else None
            sdf_grid         = d[self.sdf_grid_key] if self.sdf_grid_key and self.sdf_grid_key in d.files else None

        rng = np.random.default_rng()

        # Hold raw numpy refs for ConvONet sampling (the rest of this method
        # rebinds `surface` to a torch tensor with `surface_size` points).
        surface_raw_np  = surface
        sdf_grid_raw_np = sdf_grid
        if self.surface_sampling:
            ind = rng.choice(surface.shape[0], self.surface_size, replace=False)
            surface_enc     = surface[ind]
            surface_normals_enc = surface_normals[ind]
        else:
            surface_enc     = surface
            surface_normals_enc = surface_normals

        # Second independent sample from surface_points for Chamfer GT
        gt_ind      = rng.choice(surface.shape[0], self.gt_pc_size, replace=False)
        gt_pc       = torch.from_numpy(surface[gt_ind])
        gt_normals  = torch.from_numpy(surface_normals[gt_ind])

        surface         = torch.from_numpy(surface_enc)
        surface_normals = torch.from_numpy(surface_normals_enc)

        if self.sdf_sampling:
            pos_vol_id = vol_sdf < 0
            if pos_vol_id.sum() > self.sdf_size // 2:
                ind = np.random.default_rng().choice(pos_vol_id.sum(), self.sdf_size // 2, replace=False)
                pos_vol_points = vol_points[pos_vol_id][ind]
                pos_vol_sdf    = vol_sdf[pos_vol_id][ind]
            else:
                pos_vol_id2 = near_sdf < 0
                if pos_vol_id2.sum() > self.sdf_size // 2:
                    ind = np.random.default_rng().choice(pos_vol_id2.sum(), self.sdf_size // 2, replace=False)
                    pos_vol_points = near_points[pos_vol_id2][ind]
                    pos_vol_sdf    = near_sdf[pos_vol_id2][ind]
                else:
                    ind = np.random.default_rng().choice(vol_points.shape[0], self.sdf_size // 2, replace=False)
                    pos_vol_points = vol_points[ind]
                    pos_vol_sdf    = vol_sdf[ind]

            neg_vol_id = vol_sdf >= 0
            ind = np.random.default_rng().choice(neg_vol_id.sum(), self.sdf_size // 2, replace=False)
            neg_vol_points = vol_points[neg_vol_id][ind]
            neg_vol_sdf    = vol_sdf[neg_vol_id][ind]

            vol_points = np.concatenate([pos_vol_points, neg_vol_points])
            vol_sdf    = np.concatenate([pos_vol_sdf, neg_vol_sdf])

            ind = np.random.default_rng().choice(near_points.shape[0], self.sdf_size, replace=False)
            near_points = near_points[ind]
            near_sdf    = near_sdf[ind]

        vol_points  = torch.from_numpy(vol_points)
        vol_sdf     = torch.from_numpy(vol_sdf).float()
        near_points = torch.from_numpy(near_points)
        near_sdf    = torch.from_numpy(near_sdf).float()

        points = torch.cat([vol_points, near_points])
        sdf    = torch.cat([vol_sdf, near_sdf])

        if self.transform:
            surface, points = self.transform(surface, points)

        if self.split == 'train' and self.augment:
            perm = torch.randperm(3)
            points          = points[:, perm]
            surface         = surface[:, perm]
            gt_pc           = gt_pc[:, perm]
            gt_normals      = gt_normals[:, perm]
            surface_normals = surface_normals[:, perm]

            # Axis permutation on occ grid: permute spatial dims to match
            if occ_grid is not None:
                perm_np = perm.numpy()
                occ_grid = np.ascontiguousarray(np.transpose(occ_grid, perm_np))

            negative = torch.randint(2, size=(3,)) * 2 - 1
            points          *= negative[None]
            surface         *= negative[None]
            gt_pc           *= negative[None]
            gt_normals      *= negative[None]
            surface_normals *= negative[None]   # normals flip with axes

            # Axis flip on occ grid: flip spatial dims where negative == -1
            if occ_grid is not None:
                for ax in range(3):
                    if negative[ax] < 0:
                        occ_grid = np.flip(occ_grid, axis=ax)
                occ_grid = np.ascontiguousarray(occ_grid)

            roll  = torch.randn(1)
            yaw   = torch.randn(1)
            pitch = torch.randn(1)
            t0, t1 = torch.zeros(1), torch.ones(1)

            RX = torch.stack([
                torch.stack([t1, t0, t0]),
                torch.stack([t0, torch.cos(roll), -torch.sin(roll)]),
                torch.stack([t0, torch.sin(roll),  torch.cos(roll)]),
            ]).reshape(3, 3)
            RY = torch.stack([
                torch.stack([ torch.cos(pitch), t0, torch.sin(pitch)]),
                torch.stack([t0, t1, t0]),
                torch.stack([-torch.sin(pitch), t0, torch.cos(pitch)]),
            ]).reshape(3, 3)
            RZ = torch.stack([
                torch.stack([torch.cos(yaw), -torch.sin(yaw), t0]),
                torch.stack([torch.sin(yaw),  torch.cos(yaw), t0]),
                torch.stack([t0, t0, t1]),
            ]).reshape(3, 3)

            R = torch.mm(torch.mm(RZ, RY), RX)
            points          = torch.mm(points, R).detach()
            surface         = torch.mm(surface, R).detach()
            gt_pc           = torch.mm(gt_pc, R).detach()
            gt_normals      = torch.mm(gt_normals, R).detach()
            surface_normals = torch.mm(surface_normals, R).detach()  # R^{-T}=R for orthogonal R
            # Note: occ_grid is NOT rotated — rotation would require 3D resampling.
            # Perm + flip are exact; the small random rotation is not applied to the grid.

        occ_grid_t = torch.from_numpy(occ_grid).float() if occ_grid is not None else torch.empty(0)
        sdf_grid_t = torch.from_numpy(sdf_grid).float() if sdf_grid is not None else torch.empty(0)

        # ── ConvONet on-the-fly inputs / queries / labels ────────────────────
        # Always emit these slots so DataLoader collation has a stable schema.
        # Empty tensors when convonet_mode=False; engine ignores them.
        # NOTE: the existing `augment` path applies a small random rotation to
        # `surface`/`points` but NOT to occ_grid/sdf_grid (rotating the grid
        # would require resampling). Since labels here come from sdf_grid, a
        # rotation would break the input/label frame match. We therefore
        # require `augment=False` in convonet_mode (the ConvONet repo trains
        # without augmentation, so this matches the reference setup).
        if self.convonet_mode:
            if self.augment and self.split == 'train':
                raise ValueError(
                    'ShapeNet: convonet_mode=True is incompatible with '
                    'augment=True (rotation breaks sdf_grid label frame).')

            # Inputs: subsample raw surface to N_in points and add Gaussian noise.
            n_avail = surface_raw_np.shape[0]
            in_ind = rng.choice(n_avail, self.convonet_n_input,
                                replace=n_avail < self.convonet_n_input)
            convonet_inputs = surface_raw_np[in_ind].astype(np.float32)
            if self.convonet_input_noise > 0:
                convonet_inputs = convonet_inputs + rng.normal(
                    scale=self.convonet_input_noise, size=convonet_inputs.shape
                ).astype(np.float32)

            # Uniform query points in [-extent, extent]^3.
            q_ext = float(self.convonet_query_extent)
            convonet_queries = (rng.random((self.convonet_n_query, 3)).astype(np.float32)
                                * 2.0 - 1.0) * q_ext

            # Labels via trilinear interp of sdf_grid_R. Voxel center mapping:
            #   voxel i has world coord (2i+1)/R - 1, so continuous voxel-index
            #   coord for query q is i_cont = (q + 1) * R / 2 - 0.5.
            # CAVEAT: interpolating across the sign boundary blurs labels near
            # the surface (interp(+0.01, -0.01) = 0 → label depends on the
            # rounding direction). Acceptable for a tri-plane sanity check;
            # for cleaner labels switch to NN-lookup on occ_grid_128 (knob
            # left for follow-up).
            if sdf_grid_raw_np is not None:
                R = sdf_grid_raw_np.shape[0]
                idx_cont = (convonet_queries + 1.0) * R / 2.0 - 0.5
                # map_coordinates expects (3, M) ordered (axis0, axis1, axis2)
                # and our sdf_grid is stored with axes (x, y, z) — matches.
                sdf_at_q = map_coordinates(sdf_grid_raw_np, idx_cont.T,
                                           order=1, mode='nearest')
                convonet_labels = (sdf_at_q < 0.0).astype(np.float32)
            else:
                convonet_labels = np.zeros(self.convonet_n_query, dtype=np.float32)

            convonet_inputs_t = torch.from_numpy(convonet_inputs)
            convonet_queries_t = torch.from_numpy(convonet_queries)
            convonet_labels_t = torch.from_numpy(convonet_labels)
        else:
            convonet_inputs_t = torch.empty(0)
            convonet_queries_t = torch.empty(0)
            convonet_labels_t = torch.empty(0)

        return (points, sdf, surface, gt_pc, surface_normals, gt_normals,
                label, npz_path, occ_grid_t, sdf_grid_t,
                convonet_inputs_t, convonet_queries_t, convonet_labels_t)
