"""Does removing PC help occ? SDF+occ (no PC) vs solo vs full SDF+PC+occ joint (all calibrated)."""
import json, numpy as np
from scipy.stats import spearmanr
def load(p):
    try: return {x['shape_id']:x for x in json.load(open(f'output/ae/analysis/{p}/all_shapes.json'))}
    except FileNotFoundError: return None
SRC={
 'occ': {'solo':'failure_bins_wbce15/occ','sdf+occ(noPC)':'failure_bins_nopc/occ','sdf+pc+occ':'failure_bins_joint_wbce15/occ'},
 'sdf': {'solo':'failure_bins/sdf','sdf+occ(noPC)':'failure_bins_nopc/sdf','sdf+pc+occ':'failure_bins_joint_wbce15/sdf'},
}
for rep in ['occ','sdf']:
    unit='1-IoU' if rep=='occ' else 'CDx1e3'
    print(f'=== {rep.upper()} ({unit}, lower=better) ===')
    for tag,p in SRC[rep].items():
        d=load(p)
        if d is None: print(f'  {tag:16} (missing)'); continue
        e=np.array([v['error'] for v in d.values()],float); e=e[np.isfinite(e)]
        extra=f'  IoU_med={1-np.median(e):.3f}' if rep=='occ' else ''
        print(f'  {tag:16} mean={e.mean():7.3f}  median={np.median(e):7.3f}{extra}')
    print()
# SDF-occ correlation: full joint vs no-PC
def err(p,r):
    d=load(p); 
    return d
no=load('failure_bins_nopc/sdf'); noo=load('failure_bins_nopc/occ')
if no and noo:
    ids=[k for k in no if k in noo]
    rho=spearmanr([no[k]['error'] for k in ids],[noo[k]['error'] for k in ids]).statistic
    print(f'SDF-occ error corr (SDF+occ no-PC): {rho:+.3f}   (full joint was +0.507)')
