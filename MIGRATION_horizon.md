# Porting hybrid-gen to Horizon

Migration guide from TACC Vista (GH200, env `vedit`) to Horizon. Written 2026-12-09.
**Globus is not available on Horizon**, so the 877 G of derived data is NOT transferred — it is
**regenerated** on Horizon from 23 G of raw ShapeNetCore.v2 zips (downloadable from Hugging Face).
Assumes Horizon has SLURM + Lmod and GPUs. Allocation/partition specifics are filled in at Step 0.

## What has to move

| asset | source | size | how |
|---|---|---|---|
| code (incl. data_prep/ pipeline) | `github.com:shngt/hybrid-gen` master | small | `git clone` |
| raw ShapeNetCore.v2 zips | Hugging Face `ShapeNet/ShapeNetCore` (55 zips) | **23 G** | HF download on Horizon |
| → shapenet_v2_sdf / _p2f / _nvf | **regenerated** from the zips | (465/294/118 G) | gen scripts, on Horizon |
| joint_nvf final ckpt | `…/output/joint_nvf_v1/checkpoint-999.pth` | 5 G | scp |
| sdf-only final ckpt | `…/output/shp_v2_sdf1/checkpoint-999.pth` | 4.8 G | scp |
| off-the-shelf (optional) | `/scratch/09034/sp53252/hygen/vecset/output/shp1/checkpoint-765.pth` | 5 G | scp |

So: **no bulk transfer** — a `git clone`, a 23 G HF download, a one-time regeneration job, and ~10–15 G of
checkpoints via scp. Do NOT move the 963 G of joint checkpoint intermediates (grab 50/350/700 only if
re-running the grad-cosine probe).

## The data-regeneration pipeline (all in-repo now)
- `data_prep/download_shapenetcore.py` — pulls the 55 synset zips from HF (`ShapeNet/ShapeNetCore`). Needs an
  HF token (`huggingface-cli login`, or `export HF_TOKEN=…`). **Pass `--all`** for all 55 — the default
  (no flag) downloads only 2 synsets (`02876657,02691156`); `--synsets a,b` picks a subset.
- `data_prep/preprocess_shapenetcore.py` — 1zb/sdf_gen CUDA recipe (sphere-normalize, **no watertighting**,
  `mesh2sdf.mesh2sdf_gpu`). `--zip_dir <zips> --out <shapenet_v2_sdf> --shard k/n --workers W`. Shard across GPUs.
- `crossdecode_reimpl/gen_p2f.py` → `shapenet_v2_sdf_p2f` (exact point-to-face closest points, igl).
- `crossdecode_reimpl/gen_nvf_points.py` → `shapenet_v2_sdf_nvf` (3-band Gaussian σ 0.003/0.02/0.08).
- `data_prep/verify_shapenetcore.py` — sanity/identity check after generation.
- `data_prep/split_train.txt` / `split_val.txt` — the EXACT Random(1234) 90/10 split ids (47225 / 5247),
  `synset/model_id` per line. **Carry these** — see split caveat below.

## Step 0 — Discover Horizon's specifics
```bash
nvidia-smi --query-gpu=name,compute_cap --format=csv      # GPU arch (sm_XX) -> torch build target
module spider cuda ; module spider gcc
echo $SCRATCH $WORK ; sinfo -s
sacctmgr show assoc user=$USER format=account,partition,qos -p
scontrol show partition | grep -E "PartitionName|MaxTime|MaxNodes"
```
Pin: GPU arch (Vista=sm_90; Horizon expected Blackwell sm_100 — verify), partition names + time/QOS caps,
allocation id.

## Step 1 — Code
`git clone git@github.com:shngt/hybrid-gen.git` (set an SSH deploy key first). Everything needed — training
code, probes, decode variants, and the full `data_prep/` regeneration pipeline — is on `master`.

## Step 2 — Get + regenerate the data (replaces Globus)
```bash
huggingface-cli login                                     # or export HF_TOKEN=...
python data_prep/download_shapenetcore.py --all --out $SCRATCH/shapenetcore     # --all = ALL 55 zips (23 G on disk); WITHOUT --all it grabs only 2 default synsets
# regenerate (shard across GPUs/nodes via --shard k/n):
python data_prep/preprocess_shapenetcore.py --zip_dir $SCRATCH/shapenetcore \
       --out $SCRATCH/rotsync/shapenet_v2_sdf --shard 0/N --workers 12         # 465 G
python crossdecode_reimpl/gen_p2f.py   ...   # -> $SCRATCH/rotsync/shapenet_v2_sdf_p2f   (294 G)
python crossdecode_reimpl/gen_nvf_points.py ...  # -> $SCRATCH/rotsync/shapenet_v2_sdf_nvf (118 G)
python data_prep/verify_shapenetcore.py ...  # sanity
```
One-time GPU job (mesh2sdf) + CPU (p2f/nvf). This is exactly how the data was built originally.

### ⚠️ Split caveat (do this or results won't be comparable)
The loader builds the 90/10 split by `Random(1234)` over the *sorted glob of generated files* — identical to
Vista only if regeneration yields the exact same 52,472 ids. After generation, **assert the id set matches
`data_prep/split_{train,val}.txt`** (count must be 52,472; ideally diff the id sets). If any shapes fail to
generate differently, either fix them or switch the loader to read the split from these files instead of
re-globbing, so the held-out set (and the carried checkpoints' evals) stay valid.

## Step 3 — Checkpoints (scp ~10–15 G)
```bash
scp .../output/joint_nvf_v1/checkpoint-999.pth  horizon:$SCRATCH/.../output/joint_nvf_v1/
scp .../output/shp_v2_sdf1/checkpoint-999.pth   horizon:$SCRATCH/.../output/shp_v2_sdf1/
# optional: joint 50/350/700 (grad-cosine probe); sp53252 shp1/checkpoint-765.pth (off-the-shelf)
```
Seed runs (`*_s1/_s2`) never ran (ep 0) — relaunch fresh.

## Step 4 — Rebuild the environment (arch-specific)
```bash
conda create -n hybridgen python=3.11 -y && conda activate hybridgen
pip install torch --index-url https://download.pytorch.org/whl/<cuXYZ>    # match Horizon CUDA (Step 0)
FORCE_CUDA=1 TORCH_CUDA_ARCH_LIST="<sm, e.g. 10.0>" \
  pip install torch_cluster --no-build-isolation --no-deps               # plain install -> CPU-only -> fps error
pip install "git+https://github.com/facebookresearch/pytorch3d.git"
pip install mesh2sdf point_cloud_utils trimesh scikit-image scipy libigl tqdm huggingface_hub
pip install wandb==0.17.9       # PIN — newer wandb-core segfaulted on Vista aarch64; re-check on Horizon
# flash-attn OPTIONAL — models/utils.py fall back to SDPA, equivalent here
```
`mesh2sdf` + `libigl` + `point_cloud_utils` are needed for BOTH training and data regeneration. Build gotchas
are in `CLAUDE.md` (flash-attn GLIBC, torch_cluster FORCE_CUDA, double-backward needs MATH SDPA + single-GPU).

## Step 5 — Adapt SLURM scripts
Every `submit_v2*.sh` / `train_ls6.slurm` hardcodes Vista specifics:
- `-p gb` -> Horizon partition; `-A ASC26034` -> Horizon allocation; `-t`/nodes -> Horizon caps.
- `source …/miniconda3/…/conda.sh && conda activate vedit` -> Horizon miniforge + `hybridgen`.
- `--data_path $SCRATCH/rotsync/shapenet_v2_sdf`.
- In `resubmit_seeds.sh` / `submit_v2seed_gb.sh`: set `LIMIT`/partition to Horizon's QOS limits.
- **Keep the explicit-value sbatch form** (`--export=ALL,SEED=1,MODE=sdf`): the shell is **zsh**, which does
  NOT word-split — a `for spec; set -- $spec` loop silently mis-set MODE/SEED and jobs failed at runtime.

## Step 6 — Smoke test before any long run
```bash
python crossdecode_reimpl/grad_field_probe.py             # inference: loader + model load + autograd + GPU
torchrun --standalone --nproc_per_node=<gpus> main_ae.py --mode joint_nvf --epochs 1 ...   # DDP + pipeline
```
`torch_cluster` "Not compiled with CUDA support" -> Step 4 rebuild missed the arch.

## Step 7 — Relaunch the science
- Multi-seed no-tax replication: seeds 1,2 × {sdf, joint} (explicit `--export`) + babysitter.
- Decoy-aux control (loader flag swapping the NVF `closest` target for shuffled / random-smooth-field) — the
  pivotal A-vs-B test for whether the near-surface gain is gradient-specific or generic.
- Mechanism probes (inference; two final checkpoints).

## Step 8 — Update docs
Refresh `CLAUDE.md` (Environment + Migration) and `MIGRATION.md` with Horizon partition/arch/allocation.
