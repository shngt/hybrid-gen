# VecSetX — Joint SDF + Point Cloud Latent Study

## Goal
Does a shared latent build a *genuine hybrid* (SDF + PC) representation, or just co-locate two codes?
Ablations across decoder combos (SDF/PC/both/+occ), input (xyz vs surfel), consistency losses, and
architecture (PointNet/DeepSDF vs VecSet transformer). **Headline: fusion-vs-competition is set by
decoder capacity** — see Findings.

## Environment
```bash
conda activate vedit      # HPC (Vista/LS6): Python 3.12, PyTorch 2.6. The `vecset` env does NOT exist on HPC.
cd vecset && pip install -e .    # editable install; enables imports from subdirs (needed once per env)
```
Arch differs per system: **Vista = aarch64 (GH200), LS6 = x86_64 (A100)** → rebuild the env per-arch, never copy it.

## Data (three sets — mind the preprocessing gap)
- **Ours (watertight):** `../data/shapenet_npz_spher/<synset>/<id>.npz` — full ShapeNet, 55 cats. `pcu.make_mesh_watertight` → `mesh2sdf`. Splits `../data/shapenet_npz_spher/shapenet_{train,val}.csv`.
- **Canonical (sp53252, `1zb/sdf_gen` sphere variant, NOT watertight):** `/scratch/09034/sp53252/hygen/shapenet_sph_pts_npz/<id>.obj.npz` — 50110 flat. Same sphere normalization, raw mesh + `mesh2sdf`.
- **OOD (Objaverse):** `../data/objaverse_{ood,hard}_npz/` — regenerate via `crossdecode_reimpl/prep_objaverse_ood.py`.
- Fields: `vol_points/sdf`, `near_points/sdf`, `surface_points/normals` (ours adds `occ_grid_{64,128}`).
- ⚠️ **Watertight (ours) vs raw (canonical) → different target geometry; CD is NOT comparable across the two.**

## Key files
| File | Role |
|------|------|
| `models/pointnet_ae.py` | PointNet encoder, DeepSDF/PC/Occ decoders |
| `models/autoencoder.py` | VecSet transformer AE; cross-attn SDF/PC + patch PC decoders (`qk_norm` supported) |
| `engines/engine_ae.py` | Training loop: SDF, Chamfer, occ, consistency losses |
| `utils/{shapenet,geometry,model_builder}.py` | Loader; SDF grid/MC/Chamfer; build+encode/decode helpers |
| `configs/base.yaml` | Default hyperparameters |
| `eval/evaluate_mesh.py` | SDF eval (MC + Chamfer); PC eval direct |
| `eval/eval_cross_consistency.py` | PC↔SDF-mesh inter-decoder agreement |
| `crossdecode_reimpl/` | Working copy of sp53252 VecSet (train+eval); loads their checkpoints |
| `crossdecode_reimpl/{recon_gt_reimpl,consistency_reimpl}.py`, `eval/pointnet_ood_eval.py` | recon-vs-GT + consistency on reimpl / PointNet, incl. OOD |

## Training / Eval
```bash
python train.py configs/<config>.yaml [key=value ...]
```
Metric convention: `chamfer_l2sq` = squared-L2, summed both directions, ×10³ (`utils/geometry.py`).
Reimpl `eval.py` uses linear-L2 mean/2 — **not interconvertible**; recompute under one metric before comparing.

## Current state & findings (detail in auto-memory; legacy chairs work in `notes/chairs_results.md`)
- All models are **full-ShapeNet**: PointNet (18M, done) and reimpl VecSet (400M: `shp1` SDF, `patch1` PC, `joint_nocon`).
- Our VecSet `reimpl1k` **diverges** (24-layer trunk weight-norm runaway 395→629); QK-LN delays, doesn't fix. `[[vecset-trunk-norm-instability]]`
- **HEADLINE — joint-training effect is capacity-dependent:** joint **helps** weak PointNet (co-regularization), **hurts** strong VecSet (capacity competition). Survives + sharpens OOD: VecSet cross-decoder consistency **collapses 3.4×** on hard Objaverse; PointNet joint still helps. `[[consistency-separate-vs-joint]] [[ood-stress-test]] [[crossdecode-probe]]`
- **Mechanism hypothesis:** SDF head = global permutation-invariant cross-attn; patch PC head = per-token *local* fold. Conflicting priors on one set latent → competition. Decisive test = joint with the global `'pc'` displacement decoder instead of `patch` (needs a training run). PointNet has no set latent → no conflict → joint helps.

## Migration → LS6
Code (incl. `crossdecode_reimpl/`) on GitHub `shngt/hybrid-gen`. See `MIGRATION.md` for the checklist:
carry reimpl checkpoints (15G, scp) + `shapenet_sph_pts_npz` (724G, Globus); rebuild env (x86_64); regen OOD sets.

## Monitoring
`tensorboard --logdir output/ae/` — `loss`, `loss_{vol,near,eikonal,surface,chamfer,occ,consistency}`, `val/pred_neg_frac`, `val/loss_vol`.
