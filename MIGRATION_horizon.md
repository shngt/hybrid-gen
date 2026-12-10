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
Pin: GPU arch, partition names + time/QOS caps, allocation id.
**Verified 2026-12-10:** Horizon = 4× **NVIDIA GB200 per node, sm_100** (`TORCH_CUDA_ARCH_LIST=10.0`), aarch64,
glibc 2.39, system gcc 14.3, CUDA toolkit 13.3 (`nvcc` on PATH via the NVHPC 26.9 module), shell bash.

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

**Status (2026-12-10, done on Horizon):** `_sdf` — 52,472 / 0 errors / 465 G in 61 min on one 4-GPU node
(`data_prep/preprocess_horizon.slurm`); `data_prep/check_split.py` PASS (train/val ids identical to Vista).
`_nvf` — 52,472 / 0 fail / 118 G in ~5 min (`NPROC=140`), all files readable and finite. `_p2f` not generated.
NVF noise is seeded with `hash(mid)` (randomized per process) + trimesh's global RNG, so NVF points differ
sample-wise from Vista's (same distribution) — as they did between any two Vista runs.

**Which sets are actually needed (2026-12-10):** `_sdf` (all runs) and `_nvf` (`joint_nvf`, decoy-aux).
`_p2f` is **not needed for training** the planned runs: `joint_nvf` only uses the NVF slice of `closest`, and
the loader now zero-fills the unused vol/near slice when `_p2f` is absent (`utils/objaverse.py`). `_p2f` is
still read directly by `grad_field_probe.py` / `gain_decomp.py` (val shapes only) and by the older
`pc`/`joint`/`joint_pc`/`sdf_sobolev` modes — generate it only for those.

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

## Step 4 — Environment (done on Horizon: uv project at the repo root)
The env is a **uv project**, not conda: `pyproject.toml` + `uv.lock`, Python 3.12, `torch 2.15.0+cu134`,
venv in `.venv/`. Everything — including the three source builds — is declared there, so on a fresh checkout:
```bash
uv sync --locked          # ~15–25 min the first time (compiles 3 packages); cached afterwards
uv run python <script>    # or: source .venv/bin/activate
```
Do **not** `pip install` into `.venv`: `uv sync` removes anything not in `pyproject.toml`. Add packages with
`uv add <pkg>`.

| package | how | why |
|---|---|---|
| torch / torchvision | `pytorch-cu134` index, marked `explicit = true` | otherwise that index shadows PyPI for *every* package, incl. build deps (it only has x86 `cmake`) |
| point-cloud-utils | **source build**, git | no linux-aarch64 wheel on PyPI |
| mesh2sdf-cuda (imports as `mesh2sdf`) | **source build**, vendored in `third_party/mesh2sdf_cuda/` | the GPU `mesh2sdf_gpu` that `data_prep/preprocess_shapenetcore.py` calls (1zb/sdf_gen) — see below |
| torch-cluster | **source build**, `FORCE_CUDA=1` | no aarch64 wheel; a CPU-only build breaks `fps` |
| libigl, scikit-image, scipy, tqdm, wandb, trimesh, huggingface-hub | aarch64 wheels | — |

Horizon-specific build settings, all in `pyproject.toml` so nothing has to be exported by hand:
- **`CC`/`CXX` = `/usr/bin/gcc`/`g++`** (`[tool.uv.extra-build-variables]`). The NVHPC module exports
  `CC=nvc CXX=nvc++`; embree (inside point-cloud-utils) dies with "Unsupported compiler: NVHPC".
  point-cloud-utils builds in-tree in uv's git cache, so a failed build leaves a stale `CMakeCache.txt` with the
  old compiler — delete `~/.cache/uv/git-v2/checkouts/<hash>/<rev>/build/` before retrying.
- **CUDA extensions build against the env's torch** (`[tool.uv.extra-build-dependencies]`, `match-runtime`),
  with `TORCH_CUDA_ARCH_LIST=10.0`. That needs static metadata: torch-cluster gets it from
  `[[tool.uv.dependency-metadata]]`, mesh2sdf-cuda from its own `pyproject.toml`.
- **torch ≥ 2.15 headers require C++20.** Extensions that hardcode `-std=c++17` fail with
  `#error C++20 or later compatible compiler is required to use ATen`.
- **`nvidia-cusparselt-cu13` is overridden to `0.8.1.post1`** (`[tool.uv] override-dependencies`). torch pins
  `==0.8.1`, whose aarch64 wheel mis-tags itself `sbsa` → uv reinstalls it on every sync. post1 is
  byte-identical except the tag.
- nvcc 13.3 vs torch's CUDA 13.4 → a harmless minor-version warning.

**mesh2sdf — the guide used to say `pip install mesh2sdf`; that is the wrong package.** PyPI `mesh2sdf`
(wang-ps) is a CPU grid SDF with only `mesh2sdf.compute`; nothing in the repo calls it. The data pipeline needs
**1zb/sdf_gen's CUDA extension** (`mesh2sdf.mesh2sdf_gpu`, adapted from DualSDF), vendored at commit `6890bcc`
(MIT) with three fixes: arch from `TORCH_CUDA_ARCH_LIST` (upstream hardcoded sm_70/80/90), no forced `-std`
(upstream forced c++11), `.data<T>()` → `.data_ptr<T>()`. Validated on the GB200 against libigl's exact
point-mesh distance: max |Δ| 1.4e-7 over 200k points; signs from ray stabbing agree except rare misses
(1 / 200k on a torus).

**Not installed:**
- **pytorch3d — deliberately left out.** Upstream (0.7.9, Dec 2026) hardcodes `-std=c++17`, so it cannot
  build against torch 2.15 without patching — and nothing needs it. Its only use is
  `vecset/models/autoencoder.py:chamfer_distance`, whose only caller is that file's `__main__` self-test
  (falls back to `torch.cdist`). Training uses `engines/engine_ae.py:chamfer_loss`, eval uses
  `utils/geometry.py:chamfer_l2sq`, and `crossdecode_reimpl/` has its own numpy chamfer.
- **flash-attn** — optional; `models/utils.py` falls back to SDPA, equivalent here.
- **wandb pin dropped:** `wandb==0.17.9` was pinned for a wandb-core segfault on Vista aarch64; 0.31.3
  runs an offline init/log/finish cleanly on Horizon.

Other gotchas (double-backward needs MATH SDPA + single GPU) are in `CLAUDE.md`.

⚠️ **`pcu.signed_distance_to_mesh` magnitudes are slightly off (≤ ~0.5%)** — not a build issue: libigl's
fast-winding-number path returns `(1 − 2|w|)·d` with an approximate winding number `w`, instead of `sign·d`.
Same on x86. It affects the watertight pipeline (`preprocess_shapenet_spher.py`), not the 1zb pipeline.

## Step 5 — Adapt SLURM scripts
Every `submit_v2*.sh` / `train_ls6.slurm` hardcodes Vista specifics:
- `-p gb` -> Horizon partition; `-A ASC26034` -> Horizon allocation; `-t`/nodes -> Horizon caps.
- `source …/miniconda3/…/conda.sh && conda activate vedit` -> `source <repo>/.venv/bin/activate` (or prefix
  commands with `uv run`; with `--locked`/`--frozen` in batch jobs so a job never re-resolves or rebuilds).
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
