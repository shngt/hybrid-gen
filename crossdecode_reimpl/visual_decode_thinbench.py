"""Thin-structure benchmark: is off-the-shelf shp1 systematically better than our
single-task sdf-only model on thin/filigree shapes, or was the chandelier n=1 variance?

Same 1zb/sdf_gen recipe for both datasets => GT geometry is directly comparable, so we
can measure quantitatively. For each held-out (our VAL) shape we feed the SAME surface
points to every model, extract the SDF mesh (full, all components, mc256), and score
against the shared GT surface_points:
  - cd_l2sq  : squared-L2 Chamfer, both directions, x1e3  (our convention)
  - cd_lin   : linear-L2 Chamfer /2                        (their eval.py convention)
  - cov@tau  : fraction of GT surface points within tau of the recon  (thin-structure recall)

Fairness: a shape in OUR val may still be in sp53252's TRAIN set (memorization edge for
shp1). We tag each shape 'clean' (absent from their set) vs 'leaked' and aggregate separately.
Models: ours sdf-only, ours joint_nvf (SDF head), shp1 off-the-shelf.
"""
import numpy as np, torch, os, glob, random, json
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from skimage.measure import marching_cubes
from scipy.spatial import cKDTree
import trimesh
from models import autoencoder as A
from recon_gt_reimpl import build_grid

DEV="cuda"; RES=256; NSAMP=50000; TAUS=(0.01,0.02)
DB="/scratch/09030/shngt/rotsync/shapenet_v2_sdf"
SP="/scratch/09034/sp53252/hygen/shapenet_sph_pts_npz"
OUT="/scratch/09030/shngt/3d_joint_rep/hybrid-gen/crossdecode_reimpl/output"
MODELS=[("ours_sdf","point_vec1024x32_dim1024_depth24_nb",       f"{OUT}/shp_v2_sdf1/checkpoint-999.pth"),
        ("ours_joint","point_vec1024x32_dim1024_depth24_nb_joint_pc",f"{OUT}/joint_nvf_v1/checkpoint-999.pth"),
        ("shp1",     "point_vec1024x32_dim1024_depth24_nb",       "/scratch/09034/sp53252/hygen/vecset/output/shp1/checkpoint-765.pth")]
# thin categories (+ counts of clean / leaked to collect) and bulky controls
THIN={"03636649":(3,1),"03001627":(3,1),"04379243":(3,1),"02691156":(3,1),"04090263":(3,1),"03790512":(2,1)}
CTRL={"02958343":(2,0),"04256520":(1,0),"02876657":(1,0)}   # car, sofa, bottle

def load(name,pth):
    m=A.__dict__[name](pc_size=8192).to(DEV).eval()
    ck=torch.load(pth,map_location='cpu',weights_only=False)
    m.load_state_dict(ck.get('model',ck),strict=False)
    print(f"loaded {name:38s} ep {ck.get('epoch')}",flush=True); return m

@torch.no_grad()
def recon_pts(m,surf_in,res=RES,chunk=64**3):
    x=m.learn(m.encode(surf_in)['x'])
    g=build_grid(res); v=[]
    for i in range(0,g.shape[0],chunk):
        v.append(m.decode('sdf',x,g[i:i+chunk].unsqueeze(0)).squeeze(-1).squeeze(0).cpu())
    vol=torch.cat(v).reshape(res,res,res).numpy()
    if vol.min()>=0 or vol.max()<=0: return None,None
    vv,ff,_,_=marching_cubes(vol,level=0.0)
    vv=vv/(res-1)*2.0-1.0
    mesh=trimesh.Trimesh(vertices=vv,faces=ff,process=False)          # FULL mesh, all components
    p,_=trimesh.sample.sample_surface(mesh,NSAMP)
    return np.asarray(p,dtype=np.float32),(np.asarray(mesh.vertices),np.asarray(mesh.faces))

def metrics(pred,gt):
    tp,tg=cKDTree(pred),cKDTree(gt)
    d_pg=tg.query(pred,k=1)[0]        # pred->gt (precision side)
    d_gp=tp.query(gt,k=1)[0]          # gt->pred (recall / coverage side)
    out={"cd_l2sq":float((np.mean(d_pg**2)+np.mean(d_gp**2))*1e3),
         "cd_lin":float((d_pg.mean()+d_gp.mean())/2.0)}
    for t in TAUS: out[f"cov@{t}"]=float(np.mean(d_gp<t))
    return out

# ---- build our val split (exact loader replica) ----
allf=sorted(glob.glob(os.path.join(DB,'**','*.npz'),recursive=True))
random.Random(1234).shuffle(allf)
val=set(allf[-max(1,int(0.1*len(allf))):])
by_syn={}
for f in allf:
    if f in val: by_syn.setdefault(os.path.basename(os.path.dirname(f)),[]).append(f)
sp_ids={os.path.basename(p).split('.')[0] for p in glob.glob(os.path.join(SP,'*.npz'))}

def pick(cat,n_clean,n_leak):
    chosen=[]; cl=lk=0
    for f in by_syn.get(cat,[]):
        mid=os.path.basename(f)[:-4]; leaked=mid in sp_ids
        if not leaked and cl<n_clean: chosen.append((f,cat,mid,False)); cl+=1
        elif leaked and lk<n_leak:    chosen.append((f,cat,mid,True));  lk+=1
        if cl>=n_clean and lk>=n_leak: break
    return chosen

shapes=[]
for cat,(nc,nl) in {**THIN,**CTRL}.items(): shapes+=pick(cat,nc,nl)
print(f"selected {len(shapes)} shapes "
      f"({sum(1 for s in shapes if not s[3])} clean / {sum(1 for s in shapes if s[3])} leaked); "
      f"val={len(val)} sp_ids={len(sp_ids)}",flush=True)

models=[(nm,load(fac,pth)) for nm,fac,pth in MODELS]
rng=np.random.default_rng(0)
THINSET=set(THIN)
rows=[]; records=[]
for f,cat,mid,leaked in shapes:
    d=np.load(f); surf=d["surface_points"].astype(np.float32)
    sin=torch.from_numpy(surf[rng.choice(surf.shape[0],8192,replace=False)]).unsqueeze(0).to(DEV)
    gt=surf[rng.choice(surf.shape[0],NSAMP,replace=False)]
    rec={"cat":cat,"id":mid,"leaked":leaked,"thin":cat in THINSET}
    meshes={"GT":gt}
    for nm,m in models:
        p,md=recon_pts(m,sin)
        rec[nm]= None if p is None else metrics(p,gt)
        meshes[nm]=md if md is not None else None
    records.append(rec); rows.append((cat,mid,leaked,gt,meshes))
    tag="LEAK" if leaked else "clean"
    sstr=" | ".join(f"{nm} cd{rec[nm]['cd_l2sq']:.3f} cov@.02 {rec[nm]['cov@0.02']:.2f}" if rec[nm] else f"{nm} EMPTY" for nm,_ in models)
    print(f"[{tag}] {cat}/{mid[:10]} thin={cat in THINSET} :: {sstr}",flush=True)

# ---- aggregates ----
def agg(pred,sub):
    names=[nm for nm,_ in models]
    print(f"\n=== {sub} (n={len(pred)}) ===")
    hdr=f"{'model':12s} "+"  ".join(f"{k:>10s}" for k in ("cd_l2sq","cd_lin","cov@0.01","cov@0.02"))
    print(hdr)
    res={}
    for nm in names:
        vals=[r[nm] for r in pred if r.get(nm)]
        if not vals: print(f"{nm:12s}  (none)"); continue
        a={k:float(np.mean([v[k] for v in vals])) for k in ("cd_l2sq","cd_lin","cov@0.01","cov@0.02")}
        res[nm]=a
        print(f"{nm:12s} "+"  ".join(f"{a[k]:10.4f}" for k in ("cd_l2sq","cd_lin","cov@0.01","cov@0.02")))
    return res

summary={}
summary["thin_clean"]=agg([r for r in records if r["thin"] and not r["leaked"]],"THIN / clean (held out for BOTH)")
summary["thin_leaked"]=agg([r for r in records if r["thin"] and r["leaked"]],"THIN / leaked (shp1 may have trained on these)")
summary["ctrl_clean"]=agg([r for r in records if (not r["thin"]) and not r["leaked"]],"CONTROL bulky / clean")
json.dump({"records":records,"summary":summary,"res":RES},open(f"{OUT}/thinbench_metrics.json","w"),indent=1)
print(f"\nsaved {OUT}/thinbench_metrics.json",flush=True)

# ---- qualitative: clean thin shapes, GT | ours_sdf | ours_joint | shp1 ----
ql=[r for r in rows if (r[0] in THINSET and not r[2])][:9]
NC=1+len(models); n=len(ql)
fig=plt.figure(figsize=(3.1*NC,3.2*n))
colmap={"ours_sdf":"#b06a2c","ours_joint":"#2f8f5b","shp1":"#3b6ea5"}
for i,(cat,mid,leaked,gt,meshes) in enumerate(ql):
    P=np.stack([gt[:,0],gt[:,2],-gt[:,1]],1)
    ctr=(P.max(0)+P.min(0))/2; half=(P.max(0)-P.min(0)).max()/2*1.08
    lims=[(ctr[k]-half,ctr[k]+half) for k in range(3)]
    cols=[("GT","cloud",gt,"0.45")]+[(nm,"mesh",meshes[nm],colmap[nm]) for nm,_ in models]
    for j,(t,kind,dta,c) in enumerate(cols):
        ax=fig.add_subplot(n,NC,i*NC+j+1,projection='3d')
        if kind=="mesh" and dta is not None:
            v,fc=dta
            ax.plot_trisurf(v[:,0],v[:,2],-v[:,1],triangles=fc,color=c,edgecolor='none',linewidth=0,antialiased=False,shade=True)
        elif kind=="cloud":
            ax.scatter(dta[:,0],dta[:,2],-dta[:,1],s=1.0,c=c,alpha=0.5,linewidths=0)
        ax.set_axis_off(); ax.set_box_aspect((1,1,1))
        ax.set_xlim(*lims[0]); ax.set_ylim(*lims[1]); ax.set_zlim(*lims[2]); ax.view_init(elev=20,azim=45)
        if i==0: ax.set_title(t,fontsize=11)
        if j==0: ax.text2D(-0.04,0.5,f"{cat}\n{mid[:8]}",transform=ax.transAxes,fontsize=7,rotation=90,va='center')
plt.subplots_adjust(left=0.03,right=0.995,top=0.965,bottom=0.01,wspace=0.0,hspace=0.04)
plt.savefig(f"{OUT}/thinbench.png",dpi=135)
print(f"saved {OUT}/thinbench.png",flush=True)
