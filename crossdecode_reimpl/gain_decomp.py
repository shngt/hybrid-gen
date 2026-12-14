"""Test 3 — where does joint_nvf's near-occupancy gain over sdf-only come from?
Inference-only (forward sign only, no autograd). For held-out val shapes, predict inside/outside at
near_points with BOTH models, score occupancy IoU vs GT sign, and split the gain three ways:
  - by distance band |sdf|       (gradient-supervision story -> gain concentrates very near surface)
  - by local thickness (proxy)   (gradient story -> gain concentrates in THIN regions)
  - by category                  (thin-structure cats gain more?)
Even split across all -> "just more near-surface queries" story instead.
Thickness proxy: PCA surface normal + nearest opposite-side surface neighbour (local sheet/strut thickness).
"""
import numpy as np, torch, os, glob, random, json
from scipy.spatial import cKDTree
DEV="cuda"
DB="/scratch/09030/shngt/rotsync/shapenet_v2_sdf"; P2F="/scratch/09030/shngt/rotsync/shapenet_v2_sdf_p2f"
OUT="/scratch/09030/shngt/3d_joint_rep/hybrid-gen/crossdecode_reimpl/output"
from models import autoencoder as A
MODELS=[("sdf","point_vec1024x32_dim1024_depth24_nb",f"{OUT}/shp_v2_sdf1/checkpoint-999.pth"),
        ("joint","point_vec1024x32_dim1024_depth24_nb_joint_pc",f"{OUT}/joint_nvf_v1/checkpoint-999.pth")]
DBINS=[(0,0.0025),(0.0025,0.005),(0.005,0.01),(0.01,0.02),(0.02,0.04),(0.04,0.08)]
NSH=40; NQ=16000; NSURF=20000
CATNAME={"03636649":"lamp","03001627":"chair","04379243":"table","02691156":"plane","04090263":"rifle",
         "03790512":"moto","02958343":"car","04256520":"sofa","02876657":"bottle","02933112":"cabinet",
         "04401088":"phone","02691156":"plane","03211117":"display","04530566":"vessel","02828884":"bench"}

def load(name,pth):
    m=A.__dict__[name](pc_size=8192).to(DEV).eval()
    ck=torch.load(pth,map_location='cpu',weights_only=False); m.load_state_dict(ck.get('model',ck),strict=False)
    print("loaded",os.path.basename(os.path.dirname(pth)),flush=True); return m
@torch.no_grad()
def pred_inside(m,surf_in,q,chunk=60000):
    x=m.learn(m.encode(surf_in)['x']); out=[]
    for i in range(0,q.shape[1],chunk):
        out.append(m.decode('sdf',x,q[:,i:i+chunk]).squeeze(-1).squeeze(0).cpu())
    return (torch.cat(out).numpy()<0)   # inside = sdf<0

def thickness(surf):
    """local sheet/strut thickness at each surf point via PCA normal + nearest opposite-side neighbour.
    Fully vectorised: batched 3x3 PCA eigh + masked min over K neighbours."""
    S=surf.astype(np.float32); T=cKDTree(S); K=min(200,len(S))
    _,idx=T.query(S,k=K)                                   # (N,K)
    nb=S[idx[:,:30]]                                        # (N,30,3) for normals
    cen=nb-nb.mean(1,keepdims=True)
    cov=np.einsum('nki,nkj->nij',cen,cen)                  # (N,3,3)
    _,V=np.linalg.eigh(cov); n=V[:,:,0]                     # smallest eigenvector = normal (N,3)
    d=S[idx]-S[:,None,:]                                    # (N,K,3)
    dn=np.linalg.norm(d,axis=2)+1e-9                        # (N,K)
    dot=(d*n[:,None,:]).sum(2)/dn                           # cos vs normal
    opp=dot < -0.3                                          # opposite side of tangent plane
    dn_opp=np.where(opp,dn,np.inf)
    th=dn_opp.min(1)                                        # nearest opposite-side surf pt = local thickness
    nofind=~np.isfinite(th); th[nofind]=dn[nofind,-1]      # none in K -> thick/flat: use K-NN radius (continuous, no point-mass)
    return th.astype(np.float32)

allf=sorted(glob.glob(os.path.join(DB,'**','*.npz'),recursive=True)); random.Random(1234).shuffle(allf)
val=allf[-max(1,int(0.1*len(allf))):]
sel=[]
for f in val:
    if os.path.exists(os.path.join(P2F,os.path.relpath(f,DB))): sel.append(f)
    if len(sel)>=NSH: break
models=[(nm,load(fac,pth)) for nm,fac,pth in MODELS]
rng=np.random.default_rng(0)

# accumulators of (gt_inside, pred_inside) per model, tagged with dist-bin / thickness / cat
recs=[]  # dict per shape
TH_EDGES=None
for f in sel:
    d=np.load(f); near=d['near_points'].astype(np.float32); nsdf=d['near_sdf'].astype(np.float32)
    syn=str(d['synset']); surf=d['surface_points'].astype(np.float32)
    i=rng.choice(len(near),min(NQ,len(near)),replace=False); p=near[i]; s=nsdf[i]
    ssub=surf[rng.choice(len(surf),min(NSURF,len(surf)),replace=False)]
    th=thickness(ssub); thq=cKDTree(ssub).query(p)[1]; pth=th[thq]   # thickness at each query's nearest surf pt
    sin=torch.from_numpy(surf[rng.choice(len(surf),8192,replace=False)]).unsqueeze(0).to(DEV)
    q=torch.from_numpy(p).unsqueeze(0).to(DEV)
    gt=(s<0)
    pr={nm:pred_inside(m,sin,q) for nm,m in models}
    recs.append(dict(cat=syn,absd=np.abs(s),gt=gt,th=pth,**{f"pr_{nm}":pr[nm] for nm,_ in models}))
    print("done",os.path.basename(f)[:12],syn,flush=True)

def iou(gt,pr):
    tp=np.sum(gt&pr); fp=np.sum(~gt&pr); fn=np.sum(gt&~pr)
    return tp/(tp+fp+fn) if (tp+fp+fn)>0 else float('nan')
def gather(mask_fn):
    gt=np.concatenate([r['gt'][mask_fn(r)] for r in recs])
    s=np.concatenate([r['pr_sdf'][mask_fn(r)] for r in recs]); j=np.concatenate([r['pr_joint'][mask_fn(r)] for r in recs])
    return iou(gt,s),iou(gt,j),len(gt)

def relred(si,ji):   # relative reduction in occupancy error: (err_sdf - err_joint)/err_sdf
    es=1-si; return (es-(1-ji))/es*100 if es>0 else float('nan')
summary={"by_dist":{},"by_thick":{},"by_dist_thick":{},"by_cat":{}}
print("\n=== by distance band |sdf| ===\nband            sdf_IoU  joint_IoU   gain    rel.err.red   n")
for lo,hi in DBINS:
    si,ji,n=gather(lambda r,lo=lo,hi=hi:(r['absd']>=lo)&(r['absd']<hi))
    summary["by_dist"][f"{lo}-{hi}"]={"sdf":si,"joint":ji,"gain":ji-si,"relred":relred(si,ji),"n":n}
    print(f"{lo}-{hi:<9} {si:.4f}   {ji:.4f}   {ji-si:+.4f}   {relred(si,ji):+5.1f}%   {n}")
# thickness terciles from pooled thickness
allth=np.concatenate([r['th'] for r in recs]); qs=np.quantile(allth,[1/3,2/3])
TBANDS=[("thin",-1,qs[0]),("med",qs[0],qs[1]),("thick",qs[1],1e9)]
print(f"\n=== by local thickness (terciles @ {qs.round(3)}) ===\nband            sdf_IoU  joint_IoU   gain    rel.err.red   n")
for nm,lo,hi in TBANDS:
    si,ji,n=gather(lambda r,lo=lo,hi=hi:(r['th']>lo)&(r['th']<=hi))
    summary["by_thick"][nm]={"sdf":si,"joint":ji,"gain":ji-si,"relred":relred(si,ji),"n":n,"range":[float(max(lo,0)),float(min(hi,allth.max()))]}
    print(f"{nm:<13} {si:.4f}   {ji:.4f}   {ji-si:+.4f}   {relred(si,ji):+5.1f}%   {n}")
# 2D: thin vs thick WITHIN each distance band (de-confounds thickness from distance)
print(f"\n=== relative error reduction (%), distance x thickness ===\n{'dist band':14s}  {'thin':>8s} {'med':>8s} {'thick':>8s}")
for lo,hi in DBINS:
    row={}; cells=[]
    for nm,tl,th in TBANDS:
        si,ji,n=gather(lambda r,lo=lo,hi=hi,tl=tl,th=th:(r['absd']>=lo)&(r['absd']<hi)&(r['th']>tl)&(r['th']<=th))
        rr=relred(si,ji) if n>200 else float('nan'); row[nm]={"relred":rr,"gain":ji-si if n>0 else None,"n":n}
        cells.append(f"{rr:+6.1f}%" if n>200 else "   -  ")
    summary["by_dist_thick"][f"{lo}-{hi}"]=row
    print(f"{lo}-{hi:<9}  {cells[0]:>8s} {cells[1]:>8s} {cells[2]:>8s}")
print("\n=== by category ===\ncat           sdf_IoU  joint_IoU   gain     n")
cats=sorted({r['cat'] for r in recs})
for c in cats:
    si,ji,n=gather(lambda r,c=c:r['cat']==c)
    summary["by_cat"][c]={"name":CATNAME.get(c,c),"sdf":si,"joint":ji,"gain":ji-si,"n":n}
    print(f"{CATNAME.get(c,c):<13} {si:.4f}   {ji:.4f}   {ji-si:+.4f}  {n}")
json.dump({"nshapes":len(sel),"summary":summary},open(f"{OUT}/gain_decomp.json","w"),indent=1)
print(f"\nsaved {OUT}/gain_decomp.json")
