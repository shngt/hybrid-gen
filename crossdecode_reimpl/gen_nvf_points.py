"""NVF-faithful query points + exact p2f targets (boundary_sampling.py replica).
Sample surface, perturb by Gaussian at sigma in {0.003,0.02,0.08} with ratios
{0.5,0.49,0.01} (NVF config), target = exact closest point on mesh via igl.
Mesh normalized to the npz frame: V=(verts-shifts)*scale. Stores nvf_query_points,
nvf_closest_pt in PARALLEL dir shapenet_v2_sdf_nvf/<cat>/<id>.npz. CPU, resumable.
"""
import os, glob, io, zipfile
import numpy as np, trimesh, igl

SRC="/scratch/09030/shngt/rotsync/shapenet_v2_sdf"
DST="/scratch/09030/shngt/rotsync/shapenet_v2_sdf_nvf"
ZIPD="/scratch/09030/shngt/shapenetcore"
N=100000
SIG=[0.003,0.02,0.08]; RAT=[0.5,0.49,0.01]
CNT=[int(round(N*r)) for r in RAT]   # 50000, 49000, 1000

_zc={}
def get_zip(s):
    z=_zc.get(s)
    if z is None: z=_zc[s]=zipfile.ZipFile(os.path.join(ZIPD,s+'.zip'))
    return z

def process(npz_path):
    rel=os.path.relpath(npz_path,SRC); out=os.path.join(DST,rel)
    if os.path.exists(out): return 'skip'
    syn=rel.split('/')[0]; mid=os.path.basename(rel)[:-4]
    try:
        raw=get_zip(syn).read(f'{syn}/{mid}/models/model_normalized.obj')
        m=trimesh.load(io.BytesIO(raw),file_type='obj',skip_materials=True,process=False,force='mesh')
        F=np.asarray(m.faces,np.int32)
        if len(F)==0: return f'FAIL {rel}: no faces'
        d=np.load(npz_path)
        V=(np.asarray(m.vertices,np.float64)-d['shifts'])*float(d['scale'])
        mesh=trimesh.Trimesh(V,F,process=False)
        rng=np.random.default_rng(abs(hash(mid))%(2**32))
        qs=[]
        for sig,c in zip(SIG,CNT):
            surf,_=trimesh.sample.sample_surface(mesh,c)
            qs.append(surf + sig*rng.standard_normal((c,3)))
        q=np.concatenate(qs,0).astype(np.float64)
        C=igl.point_mesh_squared_distance(q,V,F)[2].astype(np.float32)
        os.makedirs(os.path.dirname(out),exist_ok=True)
        np.savez(out, nvf_query_points=q.astype(np.float32), nvf_closest_pt=C)
        return 'ok'
    except KeyError: return f'FAIL {rel}: obj not in zip'
    except Exception as e: return f'FAIL {rel}: {type(e).__name__} {str(e)[:60]}'

def main():
    import multiprocessing as mp
    files=sorted(glob.glob(os.path.join(SRC,'**','*.npz'),recursive=True))
    print(f"{len(files)} shapes -> {DST}  (N={N} per shape: {CNT})",flush=True)
    nproc=int(os.environ.get('NPROC',min(64,mp.cpu_count())))
    ok=skip=fail=0
    with mp.Pool(nproc) as p:
        for i,r in enumerate(p.imap_unordered(process,files,chunksize=8)):
            if r=='ok':ok+=1
            elif r=='skip':skip+=1
            else:fail+=1; print(r,flush=True)
            if (i+1)%2000==0: print(f"  {i+1}/{len(files)} ok={ok} skip={skip} fail={fail}",flush=True)
    print(f"DONE ok={ok} skip={skip} fail={fail}",flush=True)

if __name__=='__main__': main()
