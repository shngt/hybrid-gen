"""Test 4 — do the SDF loss and the point loss help or fight on the shared trunk?
For saved joint_nvf checkpoints, compute the cosine between the gradients of loss_sdf and loss_pc
w.r.t. each of the 24 trunk layers (and globally), averaged over a few fixed val batches.
Watch whether the cosine changes around ep350, where loss_pc leaves its plateau (0.0044 flat -> drops).
Positive cosine = aligned (SDF scaffolds the point head); negative = conflict.
Inference-only: no optimizer step, just two backward passes per batch (retain_graph).
"""
import numpy as np, torch, os, json
import torch.nn.functional as F
from models import autoencoder as A
from utils.objaverse import Objaverse, collate_fn
DEV="cuda"
DATA="/scratch/09030/shngt/rotsync/shapenet_v2_sdf"
RUN="/scratch/09030/shngt/3d_joint_rep/hybrid-gen/crossdecode_reimpl/output/joint_nvf_v1"
OUT="/scratch/09030/shngt/3d_joint_rep/hybrid-gen/crossdecode_reimpl/output"
FAC="point_vec1024x32_dim1024_depth24_nb_joint_pc"
EPS=[50,150,250,300,325,350,375,400,450,550,700,999]
NB=6; BS=6
crit=torch.nn.L1Loss()

ds=Objaverse(split='val',sdf_sampling=True,sdf_size=1024,surface_sampling=True,surface_size=8192,
             dataset_folder=DATA,nvf=False,nvf_joint=True)
dl=torch.utils.data.DataLoader(ds,batch_size=BS,shuffle=False,num_workers=4,collate_fn=collate_fn)
batches=[]
for b in dl:
    batches.append([x.to(DEV) if torch.is_tensor(x) else x for x in b])
    if len(batches)>=NB: break
print(f"{len(batches)} batches of {BS}",flush=True)

def build(ep):
    m=A.__dict__[FAC](pc_size=8192).to(DEV).eval()
    ck=torch.load(f"{RUN}/checkpoint-{ep}.pth",map_location='cpu',weights_only=False)
    m.load_state_dict(ck.get('model',ck),strict=False)
    return m

def two_losses(m,batch):
    points,labels,surface,closest=batch[0],batch[1],batch[2],batch[3]
    n_query=points.shape[1]; n_sdf=n_query//2; ns=surface.shape[1]
    sdf_q=points[:,:n_sdf]; nvf_q=points[:,n_sdf:]
    out=m(surface, torch.cat([sdf_q,surface,nvf_q],dim=1), decoder_names=['sdf','pc'])
    sdf=out['outputs']['sdf'].squeeze(-1)
    loss_vol=crit(sdf[:,:1024],labels[:,:1024]); loss_near=crit(sdf[:,1024:2048],labels[:,1024:2048])
    loss_surface=sdf[:,n_sdf:n_sdf+ns].abs().mean()
    loss_sdf=loss_vol+10*loss_near+loss_surface
    pred=nvf_q+out['outputs']['pc'][:,n_sdf+ns:]
    loss_pc=F.l1_loss(pred, closest[:,n_sdf:])
    return loss_sdf, loss_pc

def cos(a,b): return torch.nn.functional.cosine_similarity(a,b,dim=0).item()

results={}
for ep in EPS:
    m=build(ep)
    LP=[list(m.layers[i].parameters()) for i in range(len(m.layers))]; nL=len(LP)
    flat=[p for layer in LP for p in layer]
    per=np.zeros(nL); glob=0.0
    GS=[]; GP=[]                                            # per-batch global trunk grad (CPU) for same-task refs
    for batch in batches:
        ls,lp=two_losses(m,batch)
        gs=torch.autograd.grad(ls, flat, retain_graph=True, allow_unused=True)
        gp=torch.autograd.grad(lp, flat, retain_graph=False, allow_unused=True)
        gi=0; GA=[]; GB=[]
        for li,layer in enumerate(LP):
            a=[]; b=[]
            for _ in layer:
                x,y=gs[gi],gp[gi]; gi+=1
                if x is None or y is None: continue
                a.append(x.flatten()); b.append(y.flatten())
            if a:
                A_=torch.cat(a); B_=torch.cat(b); per[li]+=cos(A_,B_); GA.append(A_); GB.append(B_)
        gS=torch.cat(GA); gP=torch.cat(GB)
        glob+=cos(gS,gP); GS.append(gS.cpu()); GP.append(gP.cpu())
    per/=len(batches); glob/=len(batches)
    # same-task references: cosine of a loss's gradient across different batches (within-task coherence ceiling)
    def pairmean(V):
        c=[cos(V[i],V[j]) for i in range(len(V)) for j in range(i+1,len(V))]; return float(np.mean(c)) if c else float('nan')
    same_sdf=pairmean(GS); same_pc=pairmean(GP)
    results[str(ep)]={"per_layer":per.tolist(),"global":glob,"same_sdf":same_sdf,"same_pc":same_pc}
    print(f"ep {ep:4d}  cross {glob:+.4f} | same_sdf {same_sdf:+.3f} same_pc {same_pc:+.3f} | "
          f"frac {glob/max(min(same_sdf,same_pc),1e-6):+.2f}",flush=True)
    del m, GS, GP; torch.cuda.empty_cache()

json.dump({"eps":EPS,"nlayers":nL,"results":results},open(f"{OUT}/grad_cosine.json","w"),indent=1)
print(f"\nsaved {OUT}/grad_cosine.json")
print("\nep   cross_cos  same_sdf  same_pc   (cross vs within-task ceiling)")
for ep in EPS:
    r=results[str(ep)]; print(f"{ep:4d}  {r['global']:+.4f}   {r['same_sdf']:+.3f}   {r['same_pc']:+.3f}")
