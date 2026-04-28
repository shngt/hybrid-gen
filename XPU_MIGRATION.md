# CUDA → Intel XPU (Ponte Vecchio) Migration Notes

Recipe for porting a CUDA PyTorch project to Intel Data Center GPU Max
(Ponte Vecchio / PVC) on TACC Stampede3. Captured from the VecSetX port
(`pvc-port` branch). Reusable for other projects on the same hardware.

## 1. Conda env

Use a separate env (`vedit_pvc` here). Don't try to layer XPU on a CUDA env —
the wheels and Intel runtime conflict at the libsycl/libur level.

```bash
conda create -y -n <env_name> python=3.12
```

Bootstrap script lives at `vecset/scripts/bootstrap_env_pvc.sh`. Key points:

- **`torch==2.8.0` from `download.pytorch.org/whl/xpu`**. Don't use 2.6 — IPEX
  latest (2.8.10) targets torch 2.8, and pip will silently install a mismatched
  IPEX with torch 2.6 that fails at runtime.
- **`intel_extension_for_pytorch`** (unpinned). Pip resolves the matching `+xpu`
  wheel for the installed torch.
- **`oneccl_bind_pt`** is installed for backward-compat but **not used at
  runtime** — torch 2.8 has built-in `XCCL` distributed backend that's
  preferred.
- **Skip CUDA-only deps** if not actually imported: `flash-attn`, `pytorch3d`,
  `torch_cluster`, `torch_scatter`, `torch_sparse`, `spconv`, `cupy`, `numba`,
  `llvmlite`. Audit imports before deciding which are actually needed; many
  projects list deps they don't import.

## 2. Code changes

### 2a. Device-agnostic accelerator namespace

In `utils/misc.py` (or any shared util module):

```python
ACCEL_TYPE = 'xpu' if (hasattr(torch, 'xpu') and torch.xpu.is_available()) else 'cuda'
ACCEL = getattr(torch, ACCEL_TYPE)
```

Then everywhere you had `torch.cuda.X` or `device='cuda'`:

| Before | After |
|---|---|
| `torch.cuda.is_available()` | `ACCEL.is_available()` |
| `torch.cuda.device_count()` | `ACCEL.device_count()` |
| `torch.cuda.set_device(i)` | `ACCEL.set_device(i)` |
| `torch.cuda.synchronize()` | `ACCEL.synchronize()` |
| `torch.cuda.empty_cache()` | `ACCEL.empty_cache()` |
| `torch.cuda.max_memory_allocated()` | `ACCEL.max_memory_allocated()` |
| `device='cuda'` | `device=ACCEL_TYPE` |
| `.cuda()` | `.to(ACCEL_TYPE)` |

Search-and-replace targets across the project: `torch.cuda.`, `'cuda'`,
`"cuda"`, `.cuda()`. Don't blindly replace string literals though — config
files and comments often contain the word.

### 2b. Distributed backend — use XCCL, not CCL

XCCL is torch 2.8's xpu-native distributed backend; it's `default_device_backend_map['xpu']`.

```python
args.dist_backend = 'xccl' if ACCEL_TYPE == 'xpu' else 'nccl'
torch.distributed.init_process_group(backend=args.dist_backend, ...)
```

(`oneccl_bindings_for_pytorch` registers a separate `'ccl'` backend that also
works but isn't the canonical path on torch 2.8+.)

### 2c. Make `cfg.device` device-agnostic

Add `device: auto` to base config; resolve in trainer:

```python
device = torch.device(misc.ACCEL_TYPE if cfg.device == 'auto' else cfg.device)
```

### 2d. Replace torch_cluster.fps with fpsample

`torch_cluster` has no XPU build. fpsample (CPU-side, C++ bucket FPS) is the
right replacement — actually similar speed to GPU FPS at our scale because
GPU FPS is kernel-launch bound:

```python
import fpsample, numpy as np

def fps(pos, batch, ratio):
    pos_np = pos.detach().cpu().numpy().astype(np.float32, copy=False)
    batch_np = batch.detach().cpu().numpy()
    out = []
    for b in range(int(batch_np.max()) + 1):
        local = np.where(batch_np == b)[0]
        n_keep = int(len(local) * ratio)
        kept = fpsample.bucket_fps_kdline_sampling(pos_np[local], n_keep, h=5)
        out.append(local[kept])
    return torch.from_numpy(np.concatenate(out)).to(pos.device)
```

Drop-in for `torch_cluster.fps(pos, batch, ratio=...)`. Per-call cost ~25 ms
on B=8, N=8192, M=1024; ~1-2% step overhead on this codebase.

### 2e. pytorch3d Chamfer — already has fallback in most projects

Look for try/except around `from pytorch3d.loss import chamfer_distance`. If
present, the existing `torch.cdist` fallback runs on XPU. If not, write one:

```python
def chamfer(pred, gt):
    d = torch.cdist(pred.float(), gt.float())
    return d.min(dim=2)[0].mean() + d.min(dim=1)[0].mean()
```

## 3. SBATCH script (Stampede3 pvc partition)

Reference: `vecset/scripts/submit_vecset_pvc_2node_18h.sh`. Critical details:

```bash
#SBATCH --partition=pvc
#SBATCH --nodes=2                  # max usually 4 per user under qpvc
#SBATCH --ntasks-per-node=1        # one srun task per node; torchrun spawns local procs
#SBATCH --cpus-per-task=96         # full node

set -e   # NOT -eu — see (b) below

module purge
# (a) DO NOT load Stampede3's intel/24.0 or impi modules. Their older
#     libur_loader collides with the libsycl.so.8 bundled in IPEX wheel:
#     "undefined symbol: urAdapterGetLastError, version LIBUR_LOADER_0.11"
#     The IPEX wheel ships its own complete oneAPI runtime.

source /home1/09030/shngt/work/miniconda3/etc/profile.d/conda.sh
conda activate <env_name>

# (b) Drop `-u` from set: conda's impi-rt activate hook (mpivars.activate.sh)
#     reads $SETVARS_CALL defensively; with -u that becomes fatal.

# (c) oneCCL/XCCL needs these to bridge torchrun → oneCCL topology:
export CCL_PROCESS_LAUNCHER=torchrun     # NOT 'torch' — must be exactly 'torchrun'
export CCL_ATL_TRANSPORT=ofi             # bypass MPI/PMI; libfabric direct
export CCL_ZE_IPC_EXCHANGE=sockets       # default 'drmfd' often blocked on shared nodes

# Stampede3 PVC nodes present 8 xpu devices per node (4 Max 1550 cards × 2
# tiles in composite mode), each with 64 GB HBM2e.
NPROC_PER_NODE=8

srun torchrun \
    --nnodes=$SLURM_NNODES \
    --nproc_per_node=$NPROC_PER_NODE \
    --rdzv_id=$SLURM_JOB_ID \
    --rdzv_backend=c10d \
    --rdzv_endpoint=$MASTER_ADDR:$MASTER_PORT \
    train.py <config>
```

## 4. Memory caveats

- **XPU OOM error**: `RuntimeError: UR backend failed. UR backend returns:40
  (UR_RESULT_ERROR_OUT_OF_RESOURCES)`. Equivalent of CUDA OOM. Catch the same
  way; it's recoverable across iterations.
- **Peak ≫ post-iter snapshot**: in our run, training-step `max mem` reported
  32 GB / 64 GB at bs=8 looked like 50% utilization, but bs=16 OOM'd at peak
  during backward+optimizer (>64 GB). Don't size batches by post-iter logs
  alone — leave more headroom than CUDA experience suggests, or instrument peak
  with `torch.xpu.max_memory_allocated()` snapshots inside the train loop.

## 5. Tooling gaps on Stampede3

- **No `xpu-smi`** installed (system-wide). Equivalent of `nvidia-smi` doesn't
  exist as a one-liner. Workarounds:
  - Live memory polling via `torch.xpu.mem_get_info(i)` in a Python loop. This
    talks to the Level Zero driver and shows total device usage including your
    process.
  - SLURM stdout already prints `max mem:` per rank at `print_freq` intervals —
    poor man's live monitor via `tail -F`.
  - Iter-rate (the `time:` field in stdout) is your utilization proxy.
- **No `sycl-ls`, no `intel_gpu_top`** in default PATH. (sycl-ls sometimes
  ships with the IPEX wheel; check `which sycl-ls` after activating.)
- **Installing xpu-smi as user** is possible (extract official RPM) but has
  brittle library deps and the daemon-less mode is missing power/temp metrics.
  Usually not worth the time vs. the polling Python script.

## 6. Performance reference

VecSetX `vecset_full_both_ld32_noeik_midlr_spher_aug` (full ShapeNet, joint
SDF+PC, ld32, midlr, sphere-norm + aug):

- **2 nodes × 8 tiles = 16 ranks**, bs=8, accum=2 → eff_batch=256
- **~2.5 s/iter** steady state, ~19 min/epoch, ~49 h for 150 epochs
- max_mem ~32 GB / 64 GB at bs=8; bs=16 OOMs at peak

For comparison: H100 4 GPUs, bs=16, accum=4 → eff_batch=256 ran ~0.95 s/iter
on the SDF-only config. Per-tile PVC throughput ~3-4× slower than per-card
H100 in this codebase, but the 16-rank PVC node-pair sums to roughly
comparable wall-clock per epoch (the queue-depth tradeoff is what matters
more than per-tile speed).

## 7. Worktree pattern (for keeping CUDA + XPU side by side)

```bash
# from <project root>
git worktree add -b pvc-port ../<project>-pvc master
```

Result: two parallel checkouts — `<project>/` on master, `<project>-pvc/`
on the port branch. Same `.git`, separate working trees and `output/`
dirs. Move with `git worktree move`, remove with `git worktree remove`.
