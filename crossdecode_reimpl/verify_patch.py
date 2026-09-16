import torch, os
from models import autoencoder as A

DEV='cuda'
name='point_vec1024x32_dim1024_depth24_nb_patch'
pth='/scratch/09030/shngt/reimpl_ckpts/patch1/checkpoint-235.pth'

m = A.__dict__[name](pc_size=8192).to(DEV).eval()
ck = torch.load(pth, map_location='cpu', weights_only=False)
sd = ck.get('model', ck)

# STRICT load - no silent tolerance
m.load_state_dict(sd, strict=True)
print(f"STRICT load OK: {name} <- {os.path.basename(pth)} (ep{ck.get('epoch')})")

pd = m.patch_decoder
print('class            :', type(pd).__name__)
print('num_latents attr :', pd.num_latents)
print('points_per_patch :', pd.points_per_patch)
print('grid buffer      :', tuple(pd.grid.shape), '| unique coords:', sorted(set(pd.grid[:,0].tolist())))
print('predict_centers  :', pd.predict_centers)
print('folding_mlp      :', pd.folding_mlp)
print('n self-attn blks :', len(pd.self_attn_layers))

# real forward pass on a real shape
import numpy as np
d = np.load('/scratch/09030/shngt/shapenet_sph_pts_npz/1004ae81238886674d44f5db04bf14b8.obj.npz')
surf = d['surface_points'].astype('float32')
idx = np.random.default_rng(0).choice(surf.shape[0], 8192, replace=False)
pc = torch.from_numpy(surf[idx]).unsqueeze(0).to(DEV)

with torch.no_grad():
    bott = m.encode(pc)
    lat  = m.learn(bott['x'])
    out  = pd(lat)
print('encoded latent   :', tuple(lat.shape))
print('PC decoder output:', tuple(out.shape))
print('output range     : [%.3f, %.3f]  (Tanh => within [-1,1])' % (out.min().item(), out.max().item()))
print('saturated at |1| : %.4f%% of coords' % (100*(out.abs()>0.999).float().mean().item()))
