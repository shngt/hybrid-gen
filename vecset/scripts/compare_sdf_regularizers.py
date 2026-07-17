"""Clean no-normals comparison: what regularizes SDF? (all use_normals=false, chairs)"""
import json, numpy as np
def med(p):
    try: d=json.load(open(f'output/ae/analysis/{p}/all_shapes.json'))
    except FileNotFoundError: return None
    e=np.array([v['error'] for v in d],float); e=e[np.isfinite(e)]; return np.median(e), e.mean()
CFG={'SDF solo':'failure_bins/sdf','SDF+PC':'failure_bins_pointnet_both/sdf','SDF+occ':'failure_bins_sdfocc_nonorm/sdf'}
print('SDF error (CDx1e3, all use_normals=FALSE, chairs, calibrated occ):')
base=med(CFG['SDF solo'])
for tag,p in CFG.items():
    m=med(p)
    if m is None: print(f'  {tag:10} (pending)'); continue
    d=f'  Δmed={m[0]-base[0]:+.3f} ({100*(m[0]-base[0])/base[0]:+.1f}%)' if tag!='SDF solo' else ''
    print(f'  {tag:10} median={m[0]:.3f}  mean={m[1]:.2f}{d}')
