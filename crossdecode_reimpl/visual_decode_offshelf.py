"""Off-the-shelf VecSet SDF check: does the sp53252-trained shp1 checkpoint (ep765, SDF-only,
same architecture) also fail to recover the chandelier filigree at high MC resolution?
Rows = 3 thin shapes (our surface points as encoder input). Columns:
  GT | shp1 mc128 | shp1 mc256 | shp1 mc384.
Bulkier shapes (motorcycle, lamp) double as a frame/pipeline sanity control."""
import numpy as np, torch, os
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from models import autoencoder as A
from recon_gt_reimpl import build_grid, extract_mesh_skimage
DEV="cuda"; NV=20000
B="/scratch/09030/shngt/3d_joint_rep/hybrid-gen/crossdecode_reimpl/output"
DB="/scratch/09030/shngt/rotsync/shapenet_v2_sdf"
CKPT="/scratch/09034/sp53252/hygen/vecset/output/shp1/checkpoint-765.pth"
FILES=[f"{DB}/03636649/e0aa085dfdb0ac03ef3a2c64cef919d0.npz",   # chandelier (filigree)
       f"{DB}/03790512/d929925b54d82db139e5b34b546caf02.npz",   # motorcycle
       f"{DB}/04379243/88676c2f87a5b54c4500047017815f5f.npz"]   # lamp/table

def load(name,pth):
    m=A.__dict__[name](pc_size=8192).to(DEV).eval()
    ck=torch.load(pth,map_location='cpu',weights_only=False)
    miss,unexp=m.load_state_dict(ck.get('model',ck),strict=False)
    print("loaded",pth,"ep",ck.get('epoch'),"| missing",len(miss),"unexpected",len(unexp),flush=True); return m
@torch.no_grad()
def lat(m,s): return m.learn(m.encode(s)['x'])
@torch.no_grad()
def sdf_mesh(m,x,res,chunk=64**3):
    g=build_grid(res); v=[]
    for i in range(0,g.shape[0],chunk): v.append(m.decode('sdf',x,g[i:i+chunk].unsqueeze(0)).squeeze(-1).cpu())
    vol=torch.cat(v,1)[0].reshape(res,res,res).numpy(); return extract_mesh_skimage(vol,res)

m=load('point_vec1024x32_dim1024_depth24_nb', CKPT)
rng=np.random.default_rng(0)
def sub(p,n=NV): return p[rng.choice(len(p),min(n,len(p)),replace=False)] if len(p) else p
def meshdata(mesh):
    if mesh is None or len(mesh.faces)==0: return None
    return (np.asarray(mesh.vertices), np.asarray(mesh.faces))

rows=[]
for f in FILES:
    surf=np.load(f)['surface_points'].astype(np.float32)
    sin=torch.from_numpy(surf[rng.choice(surf.shape[0],8192,replace=False)]).unsqueeze(0).to(DEV)
    gt=sub(surf); x=lat(m,sin)
    row=[('GT','cloud',gt,'0.4'),
         ('shp1 mc128','mesh',meshdata(sdf_mesh(m,x,128)),'#b06a2c'),
         ('shp1 mc256','mesh',meshdata(sdf_mesh(m,x,256)),'#b06a2c'),
         ('shp1 mc384','mesh',meshdata(sdf_mesh(m,x,384)),'#b06a2c')]
    rows.append((os.path.basename(f)[:10],row))
    print("done",os.path.basename(f)[:12],flush=True)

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
            ax.scatter(d[:,0],d[:,2],-d[:,1],s=1.4,c=c,alpha=0.55,linewidths=0)
        ax.set_axis_off(); ax.set_box_aspect((1,1,1))
        ax.set_xlim(*lims[0]); ax.set_ylim(*lims[1]); ax.set_zlim(*lims[2]); ax.view_init(elev=20,azim=45)
        if i==0: ax.set_title(t,fontsize=11)
        if j==0: ax.text2D(-0.04,0.5,nm,transform=ax.transAxes,fontsize=8,rotation=90,va='center')
plt.subplots_adjust(left=0.02,right=0.995,top=0.96,bottom=0.01,wspace=0.0,hspace=0.04)
out=f"{B}/visual_decode_offshelf.png"; plt.savefig(out,dpi=135)
print("saved",out,flush=True)
