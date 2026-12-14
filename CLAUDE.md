# VecSetX — Joint SDF + Point Cloud Latent Study

## Goal
Does a shared latent build a *genuine hybrid* (SDF + PC) representation, or just co-locate two codes?
Ablations across decoder combos (SDF/PC/both/+occ), input (xyz vs surfel), consistency losses, and
architecture (PointNet/DeepSDF vs VecSet transformer). **Headline: fusion-vs-competition is set by
decoder capacity** — see Findings.

## Environment
```bash
# LS6 (current): the env is `vset`, NOT `vedit` -- $WORK sits at ~99% of its 3M-file
# quota, so a new env there fails. py3.11 / torch 2.8.0+cu128 / pytorch3d / torch_cluster.
source /work/09030/shngt/ls6/anaconda3/etc/profile.d/conda.sh && conda activate vset
# Vista (legacy): conda activate vedit
```
Run scripts from their own directory (`vecset/` or `crossdecode_reimpl/`) — there is no
`setup.py`, so `pip install -e .` does not apply; imports resolve via cwd or `PYTHONPATH`.
Package list: `requirements-ls6.txt`. Arch differs per system: **Vista = aarch64 (GH200),
LS6 = x86_64 (A100)** → rebuild per-arch, never copy.

**flash-attn on LS6:** prebuilt wheels need GLIBC 2.32 and LS6 has 2.28 — they import-fail.
Build from source (`FLASH_ATTENTION_FORCE_BUILD=TRUE FLASH_ATTN_CUDA_ARCHS=80`, gcc/12.2.0 +
cuda/12.8, ~8 min); without it both `models/utils.py` fall back to SDPA, which is equivalent
here since `window_size` is never set. Measured: flash-attn changes neither speed nor memory
for this model — attention over 1024 latents is not the bottleneck, the dim-1024 trunk FF is.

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
Reimpl (sp53252) training on LS6 — `crossdecode_reimpl/train_ls6.slurm` (multi-node, 3 GPU/node):
```bash
sbatch -N 2 train_ls6.slurm            # knobs: NAME MODE BS ACCUM BF16_COMM CKPT RESUME
```
Measured on 2 nodes (6× A100-40G), SDF mode: **89.7 shapes/s = 8.4 min/epoch** with
`CKPT=1 BF16_COMM=1 BS=32` — 6.9× the naive config. Gradient checkpointing is the big win
(BS 32 uses *less* memory than BS 8 without it); bf16 gradient compression is lossy, set
`BF16_COMM=0` for exact fidelity. **The cap is effective batch, not hardware**: shp1 used
eff 224, so BS 32 allows only ~7 ranks; more nodes either shrink BS (per-GPU throughput
collapses) or inflate lr (the `[[vecset-trunk-norm-instability]]` regime). ~4.5 days to
shp1 parity (765 epochs); `gpu-a100` caps at 8 nodes / 48h so long runs need `RESUME`.

Metric convention: `chamfer_l2sq` = squared-L2, summed both directions, ×10³ (`utils/geometry.py`).
Reimpl `eval.py` uses linear-L2 mean/2 — **not interconvertible**; recompute under one metric before comparing.

## Current state & findings (detail in auto-memory; legacy chairs work in `notes/chairs_results.md`)
- Chairs-era detail now also lives under `vecset/notes/` — `results_consolidated.md` (whole study: protocol,
  headline table, all ablations, confounds + retractions) and `results_sdf_pc.md` (the SDF+PC no-occ thread),
  plus the per-topic notes (`results_{consistency,manifold,monotonic,multihead_pc}.md`,
  `sdf_occ_hinge_investigation.md`, `gradient_conflict_analysis.md`, `latent_spectrum.md`).
  These supersede `notes/chairs_results.md` on numbers: it predates the `lambda_normal` ablation (it lists
  cross-cons λ=0.5 at 9.29, the current number is **8.10** with λ_n=0.1) and quotes the margin λ=1.0 row from a
  pre-bugfix run.
- All models are **full-ShapeNet**: PointNet (18M, done) and reimpl VecSet (400M: `shp1` SDF, `patch1` PC, `joint_nocon`).
- Our VecSet `reimpl1k` **diverges** (24-layer trunk weight-norm runaway 395→629); QK-LN delays, doesn't fix. `[[vecset-trunk-norm-instability]]`
- **HEADLINE — joint-training effect is capacity-dependent:** joint **helps** weak PointNet (co-regularization), **hurts** strong VecSet (capacity competition). Survives + sharpens OOD: VecSet cross-decoder consistency **collapses 3.4×** on hard Objaverse; PointNet joint still helps. `[[consistency-separate-vs-joint]] [[ood-stress-test]] [[crossdecode-probe]]`
- **Mechanism hypothesis:** SDF head = global permutation-invariant cross-attn; patch PC head = per-token *local* fold. Conflicting priors on one set latent → competition. Decisive test = joint with the global `'pc'` displacement decoder instead of `patch` (needs a training run). PointNet has no set latent → no conflict → joint helps.

## Migration → LS6
Code (incl. `crossdecode_reimpl/`) on GitHub `shngt/hybrid-gen`. See `MIGRATION.md` for the checklist:
carry reimpl checkpoints (15G, scp) + `shapenet_sph_pts_npz` (724G, Globus); rebuild env (x86_64); regen OOD sets.

## Monitoring
`tensorboard --logdir output/ae/` — `loss`, `loss_{vol,near,eikonal,surface,chamfer,occ,consistency}`, `val/pred_neg_frac`, `val/loss_vol`.
