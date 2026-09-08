# Migrating this project Vista → Lonestar6 (LS6)

Two hard constraints:
1. **Arch change** aarch64 (Vista/GH200) → x86_64 (LS6/A100): the conda env **cannot be copied**, must be rebuilt.
2. **Stockyard `$WORK` is ~full** (files quota near 3M, ~120G free): can't stage the datasets there — big data goes straight to LS6 `$SCRATCH` via Globus.

## 1. Code — git (already pushed)
```bash
# on LS6
cd $SCRATCH        # or wherever you want it
git clone git@github.com:shngt/hybrid-gen.git
cd hybrid-gen/vecset && pip install -e .    # after env is built (step 4)
```
Includes `crossdecode_reimpl/` (sp53252 VecSet train+eval copy — needed to load their checkpoints and train new variants) and the OOD result JSONs.

## 2. Checkpoints — scp (~15G, three files)
```bash
# on an LS6 login node
DEST=$SCRATCH/reimpl_ckpts
mkdir -p $DEST/shp1 $DEST/patch1 $DEST/joint_nocon
SRC=shngt@vista.tacc.utexas.edu:/scratch/09034/sp53252/hygen/vecset/output
scp $SRC/shp1/checkpoint-765.pth        $DEST/shp1/          # 4.8G  SDF-only
scp $SRC/patch1/checkpoint-235.pth      $DEST/patch1/        # 5.1G  patch PC
scp $SRC/joint_nocon/checkpoint-730.pth $DEST/joint_nocon/   # 5.2G  joint
```
Then set `CK=$SCRATCH/reimpl_ckpts` in `crossdecode_reimpl/submit_{ood,recon_gt}.sh`.
(Don't `scp -r` the run dirs — each holds ~150 checkpoints = hundreds of GB.)
Our PointNet best checkpoints (0.5G) similarly if needed: `output/ae/pointnet_full_{sdf,pc,both}_spher/checkpoint-best-*.pth`.

## 3. Dataset — Globus (~724G, canonical 1zb/sdf_gen data)
Both systems are Globus collections ("TACC Vista", "TACC Lonestar6"). In the Globus web app, transfer:
- source `TACC Vista:/scratch/09034/sp53252/hygen/shapenet_sph_pts_npz`  (confirm with sp53252 — their allocation)
- dest `TACC Lonestar6:$SCRATCH/shapenet_sph_pts_npz`
Globus handles the 50110 files concurrently + restart/checksums (~30–60 min). Do NOT scp 724G.
Our watertight set (`shapenet_npz_spher`, 538G) only if continuing the watertight/PointNet thread.

**Splits:** carried in-repo under `splits/` (see `splits/README.md`) — the reimpl split is *procedural*
(sorted-glob, last 10% = val; regenerable from the data), but `shapenet_val_common_clean.csv` (477, the
decontaminated eval split used by all consistency/OOD comparisons) is an intersection and must travel.
Point eval scripts at it, e.g. `--csv $REPO/splits/shapenet_val_common_clean.csv`.

## 4. Environment — rebuild on LS6 (x86_64)
No env spec is committed; regenerate from the working Vista env, then rebuild:
```bash
# on Vista (vedit active):
conda env export --from-history > /tmp/env.yml   # portable (no build strings)
pip freeze > /tmp/reqs.txt
# copy both to LS6, then on LS6:
conda create -n vedit python=3.12 -y && conda activate vedit
pip install torch --index-url https://download.pytorch.org/whl/cu124   # x86_64 CUDA wheel
pip install -r reqs.txt        # trimesh, scikit-image, scipy, einops, objaverse, point_cloud_utils, mesh2sdf, tensorboard, omegaconf...
cd hybrid-gen/vecset && pip install -e .
```
`mesh2sdf` (GPU) is only needed to *generate* new SDF data, not for recon/consistency eval.

## 5. OOD sets — regenerate on LS6 (no transfer)
```bash
python crossdecode_reimpl/prep_objaverse_ood.py     # easy set (edit CATS/OUT for the hard set)
```
Surface-only, CPU; ~10 min for 60 shapes.

## 6. Sanity check on LS6
```bash
# recon-vs-GT on the canonical val split (adjust --data/--csv to LS6 paths)
cd hybrid-gen/crossdecode_reimpl
python recon_gt_reimpl.py --model point_vec1024x32_dim1024_depth24_nb \
  --ckpt $SCRATCH/reimpl_ckpts/shp1/checkpoint-765.pth --resolution 128 --out /tmp/sanity.json
```
Expect SDF median CD ≈ 0.85 (×10³) if the transfer + env are correct.

## Notes
- LS6 GPUs are A100 (40/80G) vs Vista GH200 (120G): the 400M VecSet fits but you may need smaller batch / larger `accum_iter` to hold the effective batch.
- LS6 partitions/accounts differ from Vista (`gh`/ASC25062); update SLURM headers in the submit scripts.
