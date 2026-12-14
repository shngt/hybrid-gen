"""Clean-story visual decodes (converged, per-run best epoch):
GT | sdf-only mesh | joint_nvf mesh | pc_nvf cloud (project) | joint_nvf pc (SDF-seeded).
sdf-only=shp_v2_sdf1 ep999, pc_nvf=pc_nvfdata_v1 ep999, joint_nvf=joint_nvf_v1 ep880.
SDF via marching cubes, pc via grid-project (2-pass); joint pc is SDF-seeded (both heads)."""
import numpy as np, torch, os
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from utils.objaverse import Objaverse
from models import autoencoder as A
from recon_gt_reimpl import build_grid, extract_mesh_skimage, sample_mesh
DEV="cuda"; NQ=120000; NV=15000
B="/scratch/09030/shngt/3d_joint_rep/hybrid-gen/crossdecode_reimpl/output"

def load(name,pth):
    m=A.__dict__[name](pc_size=8192).to(DEV).eval()
    ck=torch.load(pth,map_location='cpu',weights_only=False); m.load_state_dict(ck.get('model',ck),strict=False)
    print("loaded",os.path.basename(os.path.dirname(pth)),"ep",ck.get('epoch'),flush=True); return m
@torch.no_grad()
def lat(m,s): return m.learn(m.encode(s)['x'])
@torch.no_grad()
def sdf_mesh(m,x,res=128,chunk=64**3):
    g=build_grid(res); v=[]
    for i in range(0,g.shape[0],chunk): v.append(m.decode('sdf',x,g[i:i+chunk].unsqueeze(0)).squeeze(-1).cpu())
    vol=torch.cat(v,1)[0].reshape(res,res,res).numpy(); return extract_mesh_skimage(vol,res)
@torch.no_grad()
def pc_project(m,x,q,chunk=60000):
    def disp(qq):
        o=[]
        for i in range(0,qq.shape[1],chunk): o.append(m.decode('pc',x,qq[:,i:i+chunk]))
        return torch.cat(o,1)
    p=q+disp(q); p=p+disp(p); return p[0].cpu().numpy()
@torch.no_grad()
def pc_project_seeded(m,x,res=128,shell=0.07,chunk=60000):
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
    p=seed+disp(seed); p=p+disp(p); return p[0].cpu().numpy()

m_sdf=load('point_vec1024x32_dim1024_depth24_nb',          f"{B}/shp_v2_sdf1/checkpoint-999.pth")
m_jnt=load('point_vec1024x32_dim1024_depth24_nb_joint_pc', f"{B}/joint_nvf_v1/checkpoint-880.pth")

ds=Objaverse(split='val',sdf_sampling=False,surface_sampling=False,
             dataset_folder='/scratch/09030/shngt/rotsync/shapenet_v2_sdf',return_sdf=False)
rng=np.random.default_rng(0)
files=[ds.models[i][0] for i in rng.choice(len(ds.models),8,replace=False)]
qc=torch.from_numpy(rng.uniform(-1,1,(1,NQ,3)).astype(np.float32)).to(DEV)
def sub(p,n=NV): return p[rng.choice(len(p),min(n,len(p)),replace=False)] if len(p) else p
def clip(p): p=p[np.linalg.norm(p,axis=1)<=1.05]; return sub(p)
def meshdata(mesh):
    if mesh is None or len(mesh.faces)==0: return None
    return (np.asarray(mesh.vertices), np.asarray(mesh.faces))

rows=[]
for f in files:
    surf=np.load(f)['surface_points'].astype(np.float32)
    sin=torch.from_numpy(surf[rng.choice(surf.shape[0],8192,replace=False)]).unsqueeze(0).to(DEV)
    gt=sub(surf)
    xs=lat(m_sdf,sin); xj=lat(m_jnt,sin)
    row=[('GT','cloud',gt,'0.4'),
         ('SDF-only (mesh)','mesh',meshdata(sdf_mesh(m_sdf,xs)),'#3b7dd8'),
         ('joint_nvf SDF (mesh)','mesh',meshdata(sdf_mesh(m_jnt,xj)),'#2f8f5b'),
         ('joint_nvf pc (SDF-seeded)','cloud',clip(pc_project_seeded(m_jnt,xj)),'#2f8f5b')]
    rows.append((os.path.basename(f)[:10],row))
    print("decoded",os.path.basename(f)[:12],flush=True)
    if len(rows)>=6: break

n=len(rows); NC=4; fig=plt.figure(figsize=(13,3.4*n))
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
            ax.scatter(d[:,0],d[:,2],-d[:,1],s=1.8,c=c,alpha=0.55,linewidths=0)
        ax.set_axis_off(); ax.set_box_aspect((1,1,1))
        ax.set_xlim(*lims[0]); ax.set_ylim(*lims[1]); ax.set_zlim(*lims[2]); ax.view_init(elev=20,azim=45)
        if i==0: ax.set_title(t,fontsize=11)
        if j==0: ax.text2D(-0.04,0.5,nm,transform=ax.transAxes,fontsize=8,rotation=90,va='center')
plt.subplots_adjust(left=0.02,right=0.995,top=0.97,bottom=0.01,wspace=0.0,hspace=0.04)
out=f"{B}/visual_decode_cleanstory.png"; plt.savefig(out,dpi=135)
print("saved",out,flush=True)
