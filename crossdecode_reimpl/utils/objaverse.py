
import glob
import os

import torch
from torch.utils import data
from torch.utils.data import default_collate

import numpy as np

import trimesh


def collate_fn(batch):
    transposed = list(zip(*batch))
    result = []
    for items in transposed:
        if items[0] is None:
            result.append(None)
        else:
            result.append(default_collate(list(items)))
    return result

class Objaverse(data.Dataset):
    def __init__(
        self, 
        split, 
        transform=None, 
        sdf_sampling=True, 
        sdf_size=4096, 
        surface_sampling=True, 
        surface_size=2048,
        dataset_folder='/scratch/09034/sp53252/hygen/chairs_sph_pts_npz/',
        return_sdf=True,
        nvf=False,
        nvf_joint=False,
        nvf_sdf=False,
        ):

        self.nvf = nvf
        self.nvf_joint = nvf_joint or nvf_sdf   # nvf_sdf (mode sdf_nvfq) uses the same [vol, near, nvf] layout
        self.nvf_sdf = nvf_sdf
        self.surface_size = surface_size

        self.transform = transform
        self.sdf_sampling = sdf_sampling
        self.sdf_size = sdf_size
        self.split = split

        self.surface_sampling = surface_sampling

        self.npz_folder = dataset_folder

        all_files = sorted(glob.glob(os.path.join(dataset_folder, '**', '*.npz'), recursive=True))
        # Seeded shuffle => proper category-proportional random 10% val split, and
        # IDENTICAL across DDP ranks (deterministic seed). Replaces the sorted-glob
        # tail, which on nested category dirs makes val the alphabetically-last
        # categories only, and on flat hash-named data is non-stratified.
        import random as _random
        _random.Random(1234).shuffle(all_files)
        n_val = max(1, int(0.1 * len(all_files)))
        if split == 'train':
            split_files = all_files[:-n_val]
        else:
            split_files = all_files[-n_val:]

        self.models = [(f, '') for f in split_files]
        
        self.return_sdf = return_sdf

    def __getitem__(self, idx):
        
        npz_path = self.models[idx][0]
        try:
            with np.load(npz_path) as data:
                vol_points = data['vol_points']
                vol_sdf = data['vol_sdf']
                vol_closest = data['vol_closest_pt'] if 'vol_closest_pt' in data else None
                near_points = data['near_points']
                near_sdf = data['near_sdf']
                near_closest = data['near_closest_pt'] if 'near_closest_pt' in data else None
                surface = data['surface_points']
        except Exception as e:
            idx = np.random.randint(self.__len__())
            return self.__getitem__(idx)

        # NVF-faithful sampling: query points are surface+Gaussian at sigma {0.003,0.02,
        # 0.08} (ratios 0.5/0.49/0.01), target = exact mesh closest point (shapenet_v2_sdf_nvf
        # parallel dir). Bypasses the vol/near assembly; pc loss is plain L1 over all queries.
        if getattr(self, 'nvf', False):
            base = self.npz_folder.rstrip('/'); rel = os.path.relpath(npz_path, self.npz_folder)
            nvf = os.path.join(base + '_nvf', rel)
            if not os.path.exists(nvf):
                return self.__getitem__(np.random.randint(self.__len__()))
            with np.load(nvf) as nd:
                q = nd['nvf_query_points']; c = nd['nvf_closest_pt']
            n = 2 * self.sdf_size
            qi = np.random.default_rng().choice(q.shape[0], n, replace=q.shape[0] < n)
            points  = torch.from_numpy(q[qi]).float()
            closest = torch.from_numpy(c[qi]).float()
            sdf = torch.zeros(n)                       # dummy; pc plain-L1 doesn't use sdf labels
            if self.surface_sampling:
                si = np.random.default_rng().choice(surface.shape[0], self.surface_size, replace=False)
                surface = surface[si]
            surface = torch.from_numpy(surface).float()
            if self.split == 'train':
                perm = torch.randperm(3); neg = (torch.randint(2, size=(3,)) * 2 - 1).float()
                roll, yaw, pitch = torch.randn(1), torch.randn(1), torch.randn(1)
                t0, t1 = torch.zeros(1), torch.ones(1)
                RX = torch.stack([torch.stack([t1, t0, t0]), torch.stack([t0, torch.cos(roll), -torch.sin(roll)]),
                                  torch.stack([t0, torch.sin(roll), torch.cos(roll)])]).reshape(3, 3)
                RY = torch.stack([torch.stack([torch.cos(pitch), t0, torch.sin(pitch)]), torch.stack([t0, t1, t0]),
                                  torch.stack([-torch.sin(pitch), t0, torch.cos(pitch)])]).reshape(3, 3)
                RZ = torch.stack([torch.stack([torch.cos(yaw), -torch.sin(yaw), t0]),
                                  torch.stack([torch.sin(yaw), torch.cos(yaw), t0]), torch.stack([t0, t0, t1])]).reshape(3, 3)
                R = RZ.mm(RY).mm(RX)
                points  = (points[:, perm]  * neg[None]).mm(R)
                surface = (surface[:, perm] * neg[None]).mm(R)
                closest = (closest[:, perm] * neg[None]).mm(R)
            return points, sdf, surface, closest, self.models[idx][1], npz_path

        # Closest targets for the 'pc' decoder, from a parallel dir. Prefer EXACT
        # mesh point-to-face (<folder>_p2f, xyz) over the mesh-free index target
        # (<folder>_closest, int32 idx into surface_points). Reconstruct against the
        # FULL surface_points (before the encoder-input subsample below).
        if vol_closest is None:
            base = self.npz_folder.rstrip('/')
            rel  = os.path.relpath(npz_path, self.npz_folder)
            p2f  = os.path.join(base + '_p2f', rel)       # exact p2f closest (xyz)
            idxf = os.path.join(base + '_closest', rel)   # nearest surface sample (idx)
            if os.path.exists(p2f):
                with np.load(p2f) as cd:
                    vol_closest  = cd['vol_closest_pt']
                    near_closest = cd['near_closest_pt']
            elif os.path.exists(idxf):
                with np.load(idxf) as cd:
                    vol_closest  = surface[cd['vol_closest_idx']]
                    near_closest = surface[cd['near_closest_idx']]

        if self.surface_sampling:
            ind = np.random.default_rng().choice(surface.shape[0], self.surface_size, replace=False)
            surface = surface[ind]
            # surface_normals = surface_normals[ind]
            # surface_normals = trimesh.unitize(surface_normals)
        surface = torch.from_numpy(surface)

        # surface_normals = torch.from_numpy(surface_normals).float()

        if self.sdf_sampling:
            ### make sure balanced sampling, maybe not necessary when doing sdf regression
            pos_vol_id = vol_sdf<0

            if pos_vol_id.sum() > self.sdf_size//2:
                ind = np.random.default_rng().choice(pos_vol_id.sum(), self.sdf_size//2, replace=False)
                pos_vol_points = vol_points[pos_vol_id][ind]
                pos_vol_sdf = vol_sdf[pos_vol_id][ind]
                pos_vol_closest = vol_closest[pos_vol_id][ind] if vol_closest is not None else None
            else:
                pos_vol_id = near_sdf<0
                if pos_vol_id.sum() > self.sdf_size//2:
                    ind = np.random.default_rng().choice(pos_vol_id.sum(), self.sdf_size//2, replace=False)
                    pos_vol_points = near_points[pos_vol_id][ind]
                    pos_vol_sdf = near_sdf[pos_vol_id][ind]
                    pos_vol_closest = near_closest[pos_vol_id][ind] if near_closest is not None else None
                else:
                    ind = np.random.default_rng().choice(vol_points.shape[0], self.sdf_size//2, replace=False)
                    pos_vol_points = vol_points[ind]
                    pos_vol_sdf = vol_sdf[ind]
                    pos_vol_closest = vol_closest[ind] if vol_closest is not None else None

            neg_vol_id = vol_sdf>=0

            ind = np.random.default_rng().choice(neg_vol_id.sum(), self.sdf_size//2, replace=False)
            neg_vol_points = vol_points[neg_vol_id][ind]
            neg_vol_sdf = vol_sdf[neg_vol_id][ind]
            neg_vol_closest = vol_closest[neg_vol_id][ind] if vol_closest is not None else None

            vol_points = np.concatenate([pos_vol_points, neg_vol_points], axis=0)
            vol_sdf = np.concatenate([pos_vol_sdf, neg_vol_sdf], axis=0)
            vol_closest = np.concatenate([pos_vol_closest, neg_vol_closest], axis=0) if (pos_vol_closest is not None and neg_vol_closest is not None) else None
            ###

            ind = np.random.default_rng().choice(near_points.shape[0], self.sdf_size, replace=False)
            near_points = near_points[ind]
            near_sdf = near_sdf[ind]
            near_closest = near_closest[ind] if near_closest is not None else None

        
        vol_points = torch.from_numpy(vol_points)
        vol_sdf = torch.from_numpy(vol_sdf).float()
        vol_closest = torch.from_numpy(vol_closest).float() if vol_closest is not None else None

        if self.split == 'train':
            near_points = torch.from_numpy(near_points)
            near_sdf = torch.from_numpy(near_sdf).float()
            near_closest = torch.from_numpy(near_closest).float() if near_closest is not None else None

            points = torch.cat([vol_points, near_points], dim=0)
            sdf = torch.cat([vol_sdf, near_sdf], dim=0)
            closest = torch.cat([vol_closest, near_closest], dim=0) if (vol_closest is not None and near_closest is not None) else None
        else:
            near_points = torch.from_numpy(near_points)
            near_sdf = torch.from_numpy(near_sdf).float()
            near_closest = torch.from_numpy(near_closest).float() if near_closest is not None else None

            points = torch.cat([vol_points, near_points], dim=0)
            sdf = torch.cat([vol_sdf, near_sdf], dim=0)
            closest = torch.cat([vol_closest, near_closest], dim=0) if (vol_closest is not None and near_closest is not None) else None

        # joint_nvf: append NVF-faithful query points (pc head trained as NVF intended)
        # AFTER the vol/near SDF points, BEFORE aug (so both get the same transform).
        # Layout becomes points=[vol, near, nvf]; the engine's joint_nvf branch decodes
        # SDF on [vol,near]+surface and PC on the nvf slice.
        self.nvf_pc_count = 0
        # The vol/near slice of `closest` (from _p2f) is never read by joint_nvf (the pc loss
        # uses only closest[:, n_sdf:]), so _p2f is not required: zero-fill that slice if absent.
        if getattr(self, 'nvf_joint', False):
            base = self.npz_folder.rstrip('/'); rel = os.path.relpath(npz_path, self.npz_folder)
            nvfp = os.path.join(base + '_nvf', rel)
            if os.path.exists(nvfp):
                with np.load(nvfp) as nd:
                    nq = nd['nvf_query_points']; nc = nd['nvf_closest_pt']
                if closest is None:
                    closest = torch.zeros_like(points)
                m = 2 * self.sdf_size
                ni = np.random.default_rng().choice(nq.shape[0], m, replace=nq.shape[0] < m)
                # sdf_nvfq (matched-query control): real SDF labels at the same NVF points, from the
                # parallel _nvfsdf dir (data_prep/gen_nvf_sdf.py); joint_nvf keeps zero placeholders.
                if getattr(self, 'nvf_sdf', False):
                    lp = os.path.join(base + '_nvfsdf', rel)
                    if not os.path.exists(lp):
                        return self.__getitem__(np.random.randint(self.__len__()))
                    with np.load(lp) as ld:
                        nvf_lab = torch.from_numpy(ld['nvf_sdf'][ni]).float()
                else:
                    nvf_lab = torch.zeros(m)
                points  = torch.cat([points,  torch.from_numpy(nq[ni]).float()], 0)
                closest = torch.cat([closest, torch.from_numpy(nc[ni]).float()], 0)
                sdf     = torch.cat([sdf, nvf_lab], 0)
            elif getattr(self, 'nvf_sdf', False):   # a control sample without its extra queries would break the batch
                return self.__getitem__(np.random.randint(self.__len__()))

        if self.transform:
            surface, points = self.transform(surface, points)

        ## random rotation
        if self.split == 'train':
            perm = torch.randperm(3)
            points = points[:, perm]
            surface = surface[:, perm]
            closest = closest[:, perm] if closest is not None else None

            negative = torch.randint(2, size=(3,)) * 2 - 1
            points *= negative[None]
            surface *= negative[None]
            if closest is not None:
                closest *= negative[None]

            roll = torch.randn(1)
            yaw = torch.randn(1)
            pitch = torch.randn(1)

            tensor_0 = torch.zeros(1)
            tensor_1 = torch.ones(1)

            RX = torch.stack([
                            torch.stack([tensor_1, tensor_0, tensor_0]),
                            torch.stack([tensor_0, torch.cos(roll), -torch.sin(roll)]),
                            torch.stack([tensor_0, torch.sin(roll), torch.cos(roll)])]).reshape(3,3)

            RY = torch.stack([
                            torch.stack([torch.cos(pitch), tensor_0, torch.sin(pitch)]),
                            torch.stack([tensor_0, tensor_1, tensor_0]),
                            torch.stack([-torch.sin(pitch), tensor_0, torch.cos(pitch)])]).reshape(3,3)

            RZ = torch.stack([
                            torch.stack([torch.cos(yaw), -torch.sin(yaw), tensor_0]),
                            torch.stack([torch.sin(yaw), torch.cos(yaw), tensor_0]),
                            torch.stack([tensor_0, tensor_0, tensor_1])]).reshape(3,3)

            R = torch.mm(RZ, RY)
            R = torch.mm(R, RX)

            points = torch.mm(points, R).detach()
            surface = torch.mm(surface, R).detach()
            if closest is not None:
                closest = torch.mm(closest, R).detach()
              
        if self.return_sdf is False: # return occupancies (sign) instead
            sdf = (sdf<0).float()

        return points, sdf, surface, closest, self.models[idx][1], npz_path

    def __len__(self):
        return len(self.models)
