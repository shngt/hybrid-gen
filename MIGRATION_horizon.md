# Porting hybrid-gen to Horizon

Migration guide from TACC Vista (GH200, env `vedit`) to Horizon. Written 2026-12-09.
Assumes Horizon is in the TACC ecosystem (shared Globus + allocations, SLURM + Lmod). If not,
Steps 2–3 (transfer) and the allocation bits change to whatever that cluster provides.

## What has to move

| asset | location (Vista) | size | how |
|---|---|---|---|
| code | `github.com:shngt/hybrid-gen` (branch master) | small | git |
| training data | `/scratch/09030/shngt/rotsync/shapenet_v2_sdf` | 465 G | Globus |
| p2f closest-pt targets | `…/rotsync/shapenet_v2_sdf_p2f` | 294 G | Globus |
| NVF queries | `…/rotsync/shapenet_v2_sdf_nvf` | 118 G | Globus |
| `…/shapenet_v2_sdf_closest` | — | 0 (empty) | skip |
| joint_nvf checkpoints | `…/crossdecode_reimpl/output/joint_nvf_v1` | 963 G (201 ckpts) | **selective** — carry a few |
| sdf-only final | `…/output/shp_v2_sdf1/checkpoint-999.pth` | 4.8 G | scp |
| off-the-shelf (optional) | `/scratch/09034/sp53252/hygen/vecset/output/shp1/checkpoint-765.pth` | 5 G | scp |

~877 G of data (Globus) + ~15–20 G of checkpoints you actually need (scp). **Do not move the 963 G of
joint checkpoints** — inference/decode needs only `checkpoint-999.pth`; the grad-cosine probe needs a
handful of intermediates at most (e.g. 50/350/700).

## Step 0 — Discover Horizon's specifics (everything below depends on these)
```bash
nvidia-smi --query-gpu=name,compute_cap --format=csv      # GPU model + arch (sm_XX) -> torch build target
module spider cuda ; module spider gcc                     # CUDA/gcc for building torch_cluster/pytorch3d
echo $SCRATCH $WORK ; lfs quota -u $USER $SCRATCH 2>/dev/null || true
sinfo -s                                                   # partitions
sacctmgr show assoc user=$USER format=account,partition,qos -p   # allocation(s) + QOS
scontrol show partition | grep -E "PartitionName|MaxTime|MaxNodes"
```
Pin: **GPU arch** (Vista=sm_90; Horizon expected Blackwell sm_100 — verify), **partition names + time caps
+ QOS submit/run limits** (replace gb's 12 h / 3-submit / 2-run), **allocation id**, **Globus endpoint name**.

## Step 1 — Code (via GitHub)
This session's new scripts are untracked — push them or they won't clone. **Add only the new/modified
files; leave the 212 working-tree deletions unstaged** so GitHub keeps `requirements-ls6.txt` and the
original `MIGRATION.md` (both useful for the port). On Horizon: `git clone git@github.com:shngt/hybrid-gen.git`
(set up an SSH deploy key first).

## Step 2 — Bulk data via Globus (~877 G)
app.globus.org: source = Vista scratch endpoint, path `/scratch/09030/shngt/rotsync/`; dest = Horizon
scratch, `$SCRATCH/rotsync/`. Select `shapenet_v2_sdf`, `_p2f`, `_nvf` (skip empty `_closest`). Enable
checksum verification. Never scp this volume.

## Step 3 — Checkpoints (selective, scp ~15–20 G)
```bash
scp .../output/joint_nvf_v1/checkpoint-999.pth  horizon:$SCRATCH/.../output/joint_nvf_v1/
scp .../output/shp_v2_sdf1/checkpoint-999.pth   horizon:$SCRATCH/.../output/shp_v2_sdf1/
# optional: joint intermediates 50/350/700 (grad-cosine probe); sp53252 shp1/checkpoint-765.pth (off-the-shelf)
```
The seed runs (`*_s1/_s2`) never started (ep 0) — nothing to carry; relaunch fresh.

## Step 4 — Rebuild the environment (arch-specific; cannot copy from Vista)
```bash
conda create -n hybridgen python=3.11 -y && conda activate hybridgen
pip install torch --index-url https://download.pytorch.org/whl/<cuXYZ>    # match Horizon CUDA (Step 0)
FORCE_CUDA=1 TORCH_CUDA_ARCH_LIST="<sm, e.g. 10.0>" \
  pip install torch_cluster --no-build-isolation --no-deps               # plain install -> CPU-only -> fps error
pip install "git+https://github.com/facebookresearch/pytorch3d.git"
pip install mesh2sdf point_cloud_utils trimesh scikit-image scipy libigl tqdm
pip install wandb==0.17.9       # PIN — newer wandb-core segfaulted on Vista aarch64; re-check on Horizon
# flash-attn OPTIONAL — models/utils.py fall back to SDPA, equivalent here
```
Use the restored `requirements-ls6.txt` as the full reference. Build gotchas are in `CLAUDE.md`
(flash-attn GLIBC, torch_cluster FORCE_CUDA, double-backward needs MATH SDPA backend + single-GPU for sobolev).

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
python grad_field_probe.py                               # inference: loader + model load + autograd + GPU
torchrun --standalone --nproc_per_node=<gpus> main_ae.py --mode joint_nvf --epochs 1 ...   # DDP + full pipeline
```
`torch_cluster` "Not compiled with CUDA support" -> Step 4 rebuild missed the arch.

## Step 7 — Relaunch the science
- Multi-seed no-tax replication: seeds 1,2 × {sdf, joint} (explicit `--export`) + babysitter.
- Decoy-aux control (loader flag swapping the NVF `closest` target for shuffled / random-smooth-field) — the
  pivotal A-vs-B test for whether the near-surface gain is gradient-specific or generic.
- Mechanism probes (inference; need only the two final checkpoints).

## Step 8 — Update docs
Refresh `CLAUDE.md` (Environment + Migration) and `MIGRATION.md` with Horizon partition/arch/allocation/Globus.
