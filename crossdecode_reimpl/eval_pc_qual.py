"""Qualitative eval of the 'pc' displacement decoder: grid-project (query a uniform
cube, add predicted displacement q+f(q), + one refine pass f(f)), filter, and render
pred vs GT point clouds to a montage PNG. Also reports Chamfer per shape.
"""
import argparse, os, numpy as np, torch
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from utils.objaverse import Objaverse
from models import autoencoder as A
DEV='cuda'

def load_model(name, pth):
    m=A.__dict__[name](pc_size=8192).to(DEV).eval()
    ck=torch.load(pth, map_location='cpu', weights_only=False)
    m.load_state_dict(ck.get('model', ck), strict=False)
    print(f"loaded {os.path.basename(pth)} ep{ck.get('epoch')}", flush=True)
    return m

@torch.no_grad()
def latents(m, surf):
    return m.learn(m.encode(surf)['x'])

@torch.no_grad()
def disp(m, x, q, chunk=60000):
    out=[]
    for i in range(0,q.shape[1],chunk):
        out.append(m.decode('pc', x, q[:,i:i+chunk]))
    return torch.cat(out,dim=1)

def chamfer(a,b):
    a=torch.from_numpy(a).float().unsqueeze(0); b=torch.from_numpy(b).float().unsqueeze(0)
    d=torch.cdist(a,b); return (d.min(2)[0].pow(2).mean()+d.min(1)[0].pow(2).mean()).item()*1e3

def scatter(ax,p,title,c):
    ax.scatter(p[:,0],p[:,2],-p[:,1],s=1.2,c=c,alpha=0.5,linewidths=0)
    ax.set_title(title,fontsize=8); ax.set_axis_off()
    ax.set_xlim(-1,1);ax.set_ylim(-1,1);ax.set_zlim(-1,1); ax.view_init(elev=20,azim=45)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model',default='point_vec1024x32_dim1024_depth24_nb_pc')
    p.add_argument('--ckpt',required=True)
    p.add_argument('--data',default='/scratch/09030/shngt/rotsync/shapenet_v2_sdf')
    p.add_argument('--n_shapes',type=int,default=6)
    p.add_argument('--n_queries',type=int,default=120000)
    p.add_argument('--n_viz',type=int,default=15000)
    p.add_argument('--out',required=True)
    a=p.parse_args()
    ds=Objaverse(split='val',sdf_sampling=False,surface_sampling=False,dataset_folder=a.data,return_sdf=False)
    rng=np.random.default_rng(0)
    files=[ds.models[i][0] for i in rng.choice(len(ds.models),a.n_shapes*2,replace=False)]
    m=load_model(a.model,a.ckpt)
    qcube=torch.from_numpy(rng.uniform(-1,1,(1,a.n_queries,3)).astype(np.float32)).to(DEV)

    rows=[]
    for f in files:
        try: surf=np.load(f)['surface_points'].astype(np.float32)
        except: continue
        sin=torch.from_numpy(surf[rng.choice(surf.shape[0],8192,replace=False)]).unsqueeze(0).to(DEV)
        x=latents(m,sin)
        p1=(qcube+disp(m,x,qcube))                       # 1 pass
        p2=(p1+disp(m,x,p1))                              # refine
        def prep(t):
            pp=t[0].cpu().numpy(); pp=pp[np.linalg.norm(pp,axis=1)<=1.05]
            return pp[rng.choice(len(pp),min(a.n_viz,len(pp)),replace=False)]
        pc1,pc2=prep(p1),prep(p2)
        gt=surf[rng.choice(surf.shape[0],a.n_viz,replace=False)]
        rows.append((os.path.basename(f)[:12],gt,pc1,pc2,chamfer(pc2,gt)))
        if len(rows)>=a.n_shapes: break

    n=len(rows); fig=plt.figure(figsize=(9,3*n))
    for i,(nm,gt,pc1,pc2,cd) in enumerate(rows):
        for j,(p_,t,c) in enumerate([(gt,'GT','0.4'),(pc1,'pred 1-pass','tab:blue'),(pc2,f'pred 2-pass CD={cd:.2f}','tab:green')]):
            ax=fig.add_subplot(n,3,i*3+j+1,projection='3d'); scatter(ax,p_,f"{nm}\n{t}" if j==0 else t,c)
    plt.tight_layout(); plt.savefig(a.out,dpi=110,bbox_inches='tight')
    print("median CD(2pass):",np.median([r[4] for r in rows]),flush=True)
    print("saved",a.out,flush=True)

if __name__=='__main__': main()
