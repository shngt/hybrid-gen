#!/bin/bash
#SBATCH --job-name=vecset_pvc
#SBATCH --output=output/ae/vecset_pvc_%j.out
#SBATCH --error=output/ae/vecset_pvc_%j.err
#SBATCH --partition=pvc
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=96
#SBATCH --time=18:00:00
#SBATCH --account=ASC25062
#SBATCH --mail-type=ALL
#SBATCH --mail-user=shashank.gupta@utexas.edu

set -e
# Note: -u is dropped because conda's impi-rt activate script (mpivars.activate.sh)
# references $SETVARS_CALL which oneAPI's setvars.sh leaves unset.

module purge
# Don't load Stampede3's intel/impi modules — their older libur_loader collides
# with the libsycl.so.8 bundled in the IPEX wheel ("undefined symbol:
# urAdapterGetLastError"). The IPEX wheel ships its own oneAPI runtime.

source /home1/09030/shngt/work/miniconda3/etc/profile.d/conda.sh
conda activate vedit_pvc

cd /scratch/09030/shngt/3d_joint_rep/hybrid-gen-pvc/vecset

# ── Distributed setup ─────────────────────────────────────────────────────────
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_PORT=$((29500 + SLURM_JOB_ID % 1000))

# oneCCL/XCCL config — required when launching with torchrun (vs mpiexec).
# torch launcher: tells oneCCL to read LOCAL_RANK/LOCAL_WORLD_SIZE from torchrun
# rather than calling PMI (mpiexec.hydra protocol that torchrun doesn't speak).
# ofi transport: bypasses MPI/PMI entirely; libfabric direct.
# sockets IPC: per-Intel-docs default for inter-tile communication on PVC.
export CCL_PROCESS_LAUNCHER=torchrun
export CCL_ATL_TRANSPORT=ofi
export CCL_ZE_IPC_EXCHANGE=sockets

# Stampede3 pvc nodes present 8 xpu devices per node (4 Max 1550 cards × 2 tiles in
# composite mode). Override via env var if a future node config differs.
NPROC_PER_NODE=${NPROC_PER_NODE:-8}

echo "=== Job $SLURM_JOB_ID | Nodes: $SLURM_JOB_NODELIST ==="
echo "=== MASTER: $MASTER_ADDR:$MASTER_PORT | $SLURM_NNODES x $NPROC_PER_NODE GPUs = $((SLURM_NNODES * NPROC_PER_NODE)) total ==="

# Per-rank xpu sanity (one-shot, before the long training run starts).
srun --ntasks=$SLURM_NNODES --ntasks-per-node=1 \
    bash -c 'python -c "import torch; print(\"[$(hostname)]\", \"xpu_count=\", torch.xpu.device_count())"'

# ── Launch ────────────────────────────────────────────────────────────────────
# eff_batch = batch_size * accum_iter * world_size; world_size = 2*8 = 16.
# Each config sets its own batch_size/accum_iter for the intended eff_batch
# (e.g. bs=16, accum=1 → 16*1*16 = 256).
srun torchrun \
    --nnodes=$SLURM_NNODES \
    --nproc_per_node=$NPROC_PER_NODE \
    --rdzv_id=$SLURM_JOB_ID \
    --rdzv_backend=c10d \
    --rdzv_endpoint=$MASTER_ADDR:$MASTER_PORT \
    train.py ${1:?Usage: sbatch submit_vecset_pvc_2node_18h.sh <config.yaml> [extra overrides...]} "${@:2}"
