"""occ-private dims: does reserving occ capacity recover its joint tax? (calibrated)"""
import json, numpy as np
def med(p,rep):
    try: d=json.load(open(f'output/ae/analysis/{p}/{rep}/all_shapes.json'))
    except FileNotFoundError: return None
    e=np.array([v['error'] for v in d],float); e=e[np.isfinite(e)]; return np.median(e), e.mean()
ROWS={'occ (1-IoU, lower better)':'occ','sdf (CDx1e3)':'sdf','pc (CDx1e3)':'pc'}
SRC={'occ solo':('failure_bins_wbce15',{'occ':'occ'}),  # note: occ solo only has occ
     'full joint (K=0)':('failure_bins_joint_wbce15',None),
     'occ-priv K=32':('failure_bins_occpriv32',None)}
for label,rep in ROWS.items():
    line=f'{label:26}'
    for tag,(root,_) in SRC.items():
        m=med(root,rep)
        if m is None: line+=f'  {tag}=  -  '
        else:
            extra=f'(IoU {1-m[0]:.3f})' if rep=='occ' else ''
            line+=f'  {tag}={m[0]:.3f}{extra}'
    print(line)
