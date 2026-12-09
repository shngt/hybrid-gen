"""Inference-only gradient-field probe: is joint_nvf's SDF gradient field cleaner than sdf-only's?
Tests the mechanism claim that the NVF/pc head acts like gradient (Sobolev/SALD) supervision.

For held-out val shapes, autograd the SDF head wrt query points (first-order, no training) and measure,
binned by true distance-to-surface |sdf|:
  - Eikonal residual |‖∇sdf‖ − 1|           (no GT needed)
  - normal-angle error  angle(∇sdf, g_gt)    g_gt = sign(s)·unit(p − closest_pt)  [the true SDF gradient]
Near bins come from near_points (<0.08); far bins from vol_points (>0.1) as a CONTROL — the pc head
supervises only near-surface, so if the mechanism holds joint should win near and tie far.
"""
import numpy as np, torch, os, glob, random, json
DEV="cuda"
DB="/scratch/09030/shngt/rotsync/shapenet_v2_sdf"
P2F="/scratch/09030/shngt/rotsync/shapenet_v2_sdf_p2f"
OUT="/scratch/09030/shngt/3d_joint_rep/hybrid-gen/crossdecode_reimpl/output"
from models import autoencoder as A
MODELS=[("sdf",  "point_vec1024x32_dim1024_depth24_nb",          f"{OUT}/shp_v2_sdf1/checkpoint-999.pth"),
        ("joint","point_vec1024x32_dim1024_depth24_nb_joint_pc", f"{OUT}/joint_nvf_v1/checkpoint-999.pth")]
BINS=[(0,0.0025),(0.0025,0.005),(0.005,0.01),(0.01,0.02),(0.02,0.04),(0.04,0.08),(0.10,0.30),(0.30,0.60)]
NSH=30; NQ_NEAR=4000; NQ_VOL=2500

def load(name,pth):
    m=A.__dict__[name](pc_size=8192).to(DEV).eval()
    ck=torch.load(pth,map_location='cpu',weights_only=False); m.load_state_dict(ck.get('model',ck),strict=False)
    for p in m.parameters(): p.requires_grad_(False)       # only query points are graph leaves
    print("loaded",os.path.basename(os.path.dirname(pth)),"ep",ck.get('epoch'),flush=True); return m

@torch.no_grad()
def latent(m,surf): return m.learn(m.encode(surf)['x'])

def grad_field(m,x,q,chunk=2000):
    gn=[]; gd=[]; sv=[]
    for i in range(0,q.shape[1],chunk):
        qc=q[:,i:i+chunk].clone().requires_grad_(True)
        with torch.enable_grad():
            s=m.decode('sdf',x,qc).squeeze(-1).squeeze(0)
            g,=torch.autograd.grad(s.sum(), qc)
        g=g[0]; n=g.norm(dim=1)
        gn.append(n.detach()); gd.append((g/(n[:,None]+1e-9)).detach()); sv.append(s.detach())
    return torch.cat(gn), torch.cat(gd), torch.cat(sv)

allf=sorted(glob.glob(os.path.join(DB,'**','*.npz'),recursive=True)); random.Random(1234).shuffle(allf)
val=allf[-max(1,int(0.1*len(allf))):]
sel=[]
for f in val:
    p2f=os.path.join(P2F,os.path.relpath(f,DB))
    if os.path.exists(p2f): sel.append((f,p2f))
    if len(sel)>=NSH: break
print(f"{len(sel)} val shapes with p2f",flush=True)

models=[(nm,load(fac,pth)) for nm,fac,pth in MODELS]
rng=np.random.default_rng(0)
acc={nm:{bi:{'eik':[],'ang':[],'val':[]} for bi in range(len(BINS))} for nm,_ in models}

for f,p2f in sel:
    d=np.load(f); pf=np.load(p2f)
    def take(pts,sdf,clo,n):
        i=rng.choice(len(pts),min(n,len(pts)),replace=False); return pts[i],sdf[i],clo[i]
    np_,ns,nc=take(d['near_points'],d['near_sdf'],pf['near_closest_pt'],NQ_NEAR)
    vp,vs,vc=take(d['vol_points'],d['vol_sdf'],pf['vol_closest_pt'],NQ_VOL)
    p=np.concatenate([np_,vp]).astype(np.float32); s=np.concatenate([ns,vs]).astype(np.float32)
    c=np.concatenate([nc,vc]).astype(np.float32)
    absd=np.abs(s); pc=p-c; gt=np.sign(s)[:,None]*pc/(np.linalg.norm(pc,axis=1,keepdims=True)+1e-9)
    surf=d['surface_points'].astype(np.float32)
    sin=torch.from_numpy(surf[rng.choice(len(surf),8192,replace=False)]).unsqueeze(0).to(DEV)
    q=torch.from_numpy(p).unsqueeze(0).to(DEV); gtt=torch.from_numpy(gt.astype(np.float32)).to(DEV)
    for nm,m in models:
        x=latent(m,sin)
        gn,gd,sv=grad_field(m,x,q)
        eik=(gn-1).abs().cpu().numpy()
        cos=(gd*gtt).sum(1).clamp(-1,1); ang=torch.rad2deg(torch.arccos(cos)).cpu().numpy()
        val=np.abs(sv.cpu().numpy()-s)                      # |sdf_pred - sdf_gt|  (value error)
        for bi,(lo,hi) in enumerate(BINS):
            msk=(absd>=lo)&(absd<hi)
            if msk.any():
                acc[nm][bi]['eik'].append(eik[msk]); acc[nm][bi]['ang'].append(ang[msk]); acc[nm][bi]['val'].append(val[msk])
    print("done",os.path.basename(f)[:12],flush=True)

summary={}
for nm,_ in models:
    summary[nm]={}
    for bi,(lo,hi) in enumerate(BINS):
        e=np.concatenate(acc[nm][bi]['eik']) if acc[nm][bi]['eik'] else np.array([])
        a=np.concatenate(acc[nm][bi]['ang']) if acc[nm][bi]['ang'] else np.array([])
        v=np.concatenate(acc[nm][bi]['val']) if acc[nm][bi]['val'] else np.array([])
        summary[nm][f"{lo}-{hi}"]={'n':int(e.size),
            'eik_mean':float(e.mean()) if e.size else None,'eik_med':float(np.median(e)) if e.size else None,
            'ang_mean':float(a.mean()) if a.size else None,'ang_med':float(np.median(a)) if a.size else None,
            'val_mean':float(v.mean()) if v.size else None,'val_med':float(np.median(v)) if v.size else None}
json.dump({"bins":[f"{lo}-{hi}" for lo,hi in BINS],"summary":summary,"nshapes":len(sel)},
          open(f"{OUT}/grad_probe.json","w"),indent=1)
print(f"\nsaved {OUT}/grad_probe.json")
# Key test: relative joint-vs-sdf reduction in GRADIENT error (eik, ang) vs VALUE error (val).
# gradient-supervision fingerprint = gradient error drops MORE than value error.
def rr(S,J,k): return (S-J)/S*100 if (S and J is not None and S!=0) else float('nan')
print(f"\n{'bin':13s} | {'val_err s->j':>16s} | {'eik s->j':>16s} | {'ang s->j':>16s}  (mean; %=rel.reduction)")
for bi,(lo,hi) in enumerate(BINS):
    k=f"{lo}-{hi}"; S=summary['sdf'][k]; J=summary['joint'][k]
    if S['eik_mean'] is None: continue
    rv=rr(S['val_mean'],J['val_mean'],k); re=rr(S['eik_mean'],J['eik_mean'],k); ra=rr(S['ang_mean'],J['ang_mean'],k)
    print(f"{k:13s} | {S['val_mean']:.4f}->{J['val_mean']:.4f} {rv:+4.0f}% | "
          f"{S['eik_mean']:.3f}->{J['eik_mean']:.3f} {re:+4.0f}% | {S['ang_mean']:5.1f}->{J['ang_mean']:5.1f} {ra:+4.0f}%")
