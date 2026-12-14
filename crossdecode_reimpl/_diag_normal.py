import torch, numpy as np, glob, os
from torch.nn.attention import sdpa_kernel, SDPBackend
import torch.nn.functional as F
from models import autoencoder as A
from utils.objaverse import Objaverse
DEV='cuda'
ck=max(glob.glob('output/sdf_sobolev_v2_1/checkpoint-*.pth'), key=lambda p:int(p.split('-')[-1].split('.')[0]))
m=A.point_vec1024x32_dim1024_depth24_nb(pc_size=8192).to(DEV).eval()
st=torch.load(ck,map_location='cpu',weights_only=False); m.load_state_dict(st.get('model',st),strict=True)
print("ckpt",os.path.basename(ck),"ep",st.get('epoch'))
ds=Objaverse(split='val', sdf_sampling=True, sdf_size=1024, surface_sampling=True, surface_size=8192,
             dataset_folder='/scratch/09030/shngt/rotsync/shapenet_v2_sdf')
def pool_stats(name, q, cp, labels, x):
    q=q.clone().requires_grad_(True)
    with sdpa_kernel(SDPBackend.MATH):
        f=m.decode('sdf',x,q).squeeze(-1)
        g=torch.autograd.grad(f.sum(), q, create_graph=False)[0]
    gn=g.norm(dim=-1)                                   # |grad f|
    n_gt=F.normalize(q.detach()-cp,dim=-1)*torch.sign(f.detach()).unsqueeze(-1)
    cos=(F.normalize(g,dim=-1)*n_gt).sum(-1)            # direction alignment
    # sign convention check: does sign(f) match sign(label)?
    sign_match=(torch.sign(f.detach())==torch.sign(labels)).float().mean()
    print(f"  {name}: |grad f| {gn.mean():.3f}  cos(grad,n_gt) {cos.mean():.3f}  "
          f"||grad-n_gt|| {(g-n_gt).norm(dim=-1).mean():.3f}  sign(f)==sign(label) {sign_match:.2f}")
    return cos.mean().item()
for i in range(3):
    b=ds[i]; pts,lab,surf = b[0][None].to(DEV), b[1][None].to(DEV), b[2][None].to(DEV)
    cl=b[3][None].to(DEV) if b[3] is not None else None
    with sdpa_kernel(SDPBackend.MATH):
        x=m.learn(m.encode(surf)['x'])
    print(f"shape {i}: closest present={cl is not None}")
    pool_stats("vol ", pts[:,:1024], cl[:,:1024], lab[:,:1024], x)
    pool_stats("near", pts[:,1024:2048], cl[:,1024:2048], lab[:,1024:2048], x)
