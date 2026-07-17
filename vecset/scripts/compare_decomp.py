"""Full 2x2 decomposition of occ's shared-encoder tax (calibrated occ, wbce15)."""
import json, numpy as np
def load(p):
    try: return {x['shape_id']:x for x in json.load(open(f'output/ae/analysis/{p}/all_shapes.json'))}
    except FileNotFoundError: return None
def med(p,r):
    d=load(p)
    if d is None: return None
    e=np.array([v['error'] for v in d.values()],float); e=e[np.isfinite(e)]
    return np.median(e), e.mean()
CFG={'solo':{'occ':'failure_bins_wbce15/occ','pc':'failure_bins/pc','sdf':'failure_bins/sdf'},
     'SDF+occ':{'occ':'failure_bins_nopc/occ','sdf':'failure_bins_nopc/sdf'},
     'PC+occ':{'occ':'failure_bins_nosdf/occ','pc':'failure_bins_nosdf/pc'},
     'SDF+PC+occ':{'occ':'failure_bins_joint_wbce15/occ','pc':'failure_bins_joint_wbce15/pc','sdf':'failure_bins_joint_wbce15/sdf'}}
print('OCC 2x2 (median IoU; higher=better):')
def iou(cfg):
    m=med(CFG[cfg].get('occ'),'occ'); return f'{1-m[0]:.3f}' if m else '   -  '
print(f"           {'no PC':>10}{'with PC':>10}")
print(f"  no SDF   {iou('solo'):>10}{iou('PC+occ'):>10}")
print(f"  with SDF {iou('SDF+occ'):>10}{iou('SDF+PC+occ'):>10}")
print('\nPer-rep median error across configs (sdf/pc CDx1e3, occ 1-IoU):')
for rep in ['sdf','pc','occ']:
    row=f'  {rep:4}'
    for cfg in ['solo','SDF+occ','PC+occ','SDF+PC+occ']:
        m=med(CFG[cfg].get(rep),rep) if rep in CFG[cfg] else None
        row+=f'  {cfg}={m[0]:.3f}' if m else f'  {cfg}=  -  '
    print(row)
