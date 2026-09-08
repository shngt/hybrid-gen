"""Download an Objaverse OOD set and preprocess to npz matching the reimpl
training normalization (1zb/sdf_gen sphere variant, per create_data_sph_pts.py):
bbox-center + unit-sphere, then sample surface_points. Only surface_points is
needed for recon-vs-GT eval (no mesh2sdf/GPU).

EASY set: CATS below. HARD set: swap CATS to thin/high-genus categories and
change OUT to objaverse_hard_npz, e.g.
  CATS = ['bicycle','chandelier','windmill','fan','spider','necklace',
          'birdcage','ladder','shopping_cart','wheelchair']
"""
import os, csv, numpy as np, trimesh, objaverse

OUT = "/scratch/09030/shngt/3d_joint_rep/data/objaverse_ood_npz"
N_SURF = 125000
PER_CAT = 6
CATS = ['dog','cat','horse','elephant','bird','fish','banana','apple','teddy_bear','duck']
SEED = 0

def normalize(v):
    shifts = (v.max(0) + v.min(0)) / 2.0
    v = v - shifts
    scale = 1.0 / np.linalg.norm(v, axis=1).max()
    return v * scale, shifts, scale

def main():
    rng = np.random.default_rng(SEED)
    os.makedirs(OUT, exist_ok=True)
    lvis = objaverse.load_lvis_annotations()
    picks = []
    for c in CATS:
        uids = lvis.get(c, [])
        if not uids: continue
        idx = rng.choice(len(uids), min(PER_CAT, len(uids)), replace=False)
        picks += [(c, uids[i]) for i in idx]
    uids = [u for _, u in picks]
    print(f"downloading {len(uids)} objects across {len(CATS)} cats ...")
    paths = objaverse.load_objects(uids=uids, download_processes=4)

    rows, n_ok, n_fail = [], 0, 0
    for cat, uid in picks:
        gp = paths.get(uid)
        if gp is None or not os.path.exists(gp):
            n_fail += 1; continue
        try:
            m = trimesh.load(gp, skip_materials=True, process=False, force='mesh')
            if not isinstance(m, trimesh.Trimesh) or len(m.faces) == 0:
                n_fail += 1; continue
            v, shifts, scale = normalize(np.asarray(m.vertices, dtype=np.float64))
            m2 = trimesh.Trimesh(vertices=v, faces=m.faces, process=False)
            pts, _ = trimesh.sample.sample_surface(m2, N_SURF)
            np.savez(os.path.join(OUT, uid + '.obj.npz'),
                     surface_points=np.asarray(pts, dtype=np.float32),
                     shifts=shifts.astype(np.float32), scale=np.float32(scale),
                     category=cat)
            rows.append((cat, uid)); n_ok += 1
            if n_ok % 10 == 0: print(f"  {n_ok} done")
        except Exception as e:
            print(f"  fail {uid[:8]} ({cat}): {e}"); n_fail += 1

    with open(os.path.join(OUT, 'objaverse_ood.csv'), 'w', newline='') as f:
        csv.writer(f).writerows(rows)
    print(f"\nOK {n_ok}  FAIL {n_fail}  -> {OUT}")

if __name__ == '__main__':
    main()
