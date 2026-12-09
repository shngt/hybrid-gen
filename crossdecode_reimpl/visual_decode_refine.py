"""Refinement probe for thin structures (joint_nvf ep999):
  Q1 does fine geometry emerge at higher marching-cubes resolution? -> SDF mesh @128/256/384
  Q2 does an extra NVF projection pass clean the cloud? -> pc SDF-seeded 2-pass vs 3-pass
Rows = 3 thin shapes (chandelier, motorcycle, lamp/table). Columns:
  GT | SDF mc128 | SDF mc256 | SDF mc384 | pc 2-pass | pc 3-pass."""
import numpy as np, torch, os
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from models import autoencoder as A
from recon_gt_reimpl import build_grid, extract_mesh_skimage, sample_mesh
DEV="cuda"; NV=20000
B="/scratch/09030/shngt/3d_joint_rep/hybrid-gen/crossdecode_reimpl/output"
DB="/scratch/09030/shngt/rotsync/shapenet_v2_sdf"
FILES=[f"{DB}/03636649/9896b288bc97e6556bcc48b8d936ddf4.npz",   # lamp (thin stem/shade) - clean recon in our regime
       f"{DB}/03790512/d929925b54d82db139e5b34b546caf02.npz",   # motorcycle (spokes)
       f"{DB}/04379243/88676c2f87a5b54c4500047017815f5f.npz"]   # lamp/table (thin legs)

def load(name,pth):
    m=A.__dict__[name](pc_size=8192).to(DEV).eval()
    ck=torch.load(pth,map_location='cpu',weights_only=False); m.load_state_dict(ck.get('model',ck),strict=False)
    print("loaded",os.path.basename(os.path.dirname(pth)),"ep",ck.get('epoch'),flush=True); return m
@torch.no_grad()
def lat(m,s): return m.learn(m.encode(s)['x'])
@torch.no_grad()
def sdf_mesh(m,x,res,chunk=64**3):
    g=build_grid(res); v=[]
    for i in range(0,g.shape[0],chunk): v.append(m.decode('sdf',x,g[i:i+chunk].unsqueeze(0)).squeeze(-1).cpu())
    vol=torch.cat(v,1)[0].reshape(res,res,res).numpy(); return extract_mesh_skimage(vol,res)
@torch.no_grad()
def pc_seeded(m,x,res=160,shell=0.07,chunk=60000,passes=2):
    g=build_grid(res).to(DEV); sdf=[]
    for i in range(0,g.shape[0],chunk):
        sdf.append(m.decode('sdf',x,g[i:i+chunk].unsqueeze(0)).squeeze(-1).squeeze(0))
    sdf=torch.cat(sdf); seed=g[sdf.abs()<shell]
    if seed.shape[0]==0: return np.zeros((1,3),dtype=np.float32)
    seed=seed.unsqueeze(0)
    def disp(qq):
        o=[]
        for i in range(0,qq.shape[1],chunk): o.append(m.decode('pc',x,qq[:,i:i+chunk]))
        return torch.cat(o,1)
    p=seed
    for _ in range(passes): p=p+disp(p)
    return p[0].cpu().numpy()

m_jnt=load('point_vec1024x32_dim1024_depth24_nb_joint_pc', f"{B}/joint_nvf_v1/checkpoint-999.pth")

def sub(p,n=NV): return p[np.random.default_rng(0).choice(len(p),min(n,len(p)),replace=False)] if len(p) else p
def clip(p): p=p[np.linalg.norm(p,axis=1)<=1.05]; return sub(p)
def meshdata(mesh):
    if mesh is None or len(mesh.faces)==0: return None
    return (np.asarray(mesh.vertices), np.asarray(mesh.faces))

rng=np.random.default_rng(0)
rows=[]
for f in FILES:
    surf=np.load(f)['surface_points'].astype(np.float32)
    sin=torch.from_numpy(surf[rng.choice(surf.shape[0],8192,replace=False)]).unsqueeze(0).to(DEV)
    gt=sub(surf); x=lat(m_jnt,sin)
    row=[('GT','cloud',gt,'0.4'),
         ('SDF mc128','mesh',meshdata(sdf_mesh(m_jnt,x,128)),'#2f8f5b'),
         ('SDF mc256','mesh',meshdata(sdf_mesh(m_jnt,x,256)),'#2f8f5b'),
         ('SDF mc384','mesh',meshdata(sdf_mesh(m_jnt,x,384)),'#2f8f5b'),
         ('pc 2-pass','cloud',clip(pc_seeded(m_jnt,x,passes=2)),'#3fae7a'),
         ('pc 3-pass','cloud',clip(pc_seeded(m_jnt,x,passes=3)),'#3fae7a')]
    rows.append((os.path.basename(f)[:10],row))
    print("done",os.path.basename(f)[:12],flush=True)

n=len(rows); NC=6; fig=plt.figure(figsize=(19,3.4*n))
for i,(nm,row) in enumerate(rows):
    gt=row[0][2]; P=np.stack([gt[:,0],gt[:,2],-gt[:,1]],1)
    ctr=(P.max(0)+P.min(0))/2; half=(P.max(0)-P.min(0)).max()/2*1.08
    lims=[(ctr[k]-half,ctr[k]+half) for k in range(3)]
    for j,(t,kind,d,c) in enumerate(row):
        ax=fig.add_subplot(n,NC,i*NC+j+1,projection='3d')
        if kind=='mesh' and d is not None:
            v,fc=d
            ax.plot_trisurf(v[:,0],v[:,2],-v[:,1],triangles=fc,color=c,
                            edgecolor='none',linewidth=0,antialiased=False,shade=True)
        elif kind=='cloud':
            ax.scatter(d[:,0],d[:,2],-d[:,1],s=1.4,c=c,alpha=0.55,linewidths=0)
        ax.set_axis_off(); ax.set_box_aspect((1,1,1))
        ax.set_xlim(*lims[0]); ax.set_ylim(*lims[1]); ax.set_zlim(*lims[2]); ax.view_init(elev=20,azim=45)
        if i==0: ax.set_title(t,fontsize=11)
        if j==0: ax.text2D(-0.04,0.5,nm,transform=ax.transAxes,fontsize=8,rotation=90,va='center')
plt.subplots_adjust(left=0.02,right=0.995,top=0.96,bottom=0.01,wspace=0.0,hspace=0.04)
out=f"{B}/visual_decode_refine.png"; plt.savefig(out,dpi=135)
print("saved",out,flush=True)
