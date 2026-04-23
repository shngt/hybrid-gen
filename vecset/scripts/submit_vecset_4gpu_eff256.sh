#!/bin/bash
#SBATCH --job-name=vecset_eff256
#SBATCH --output=output/ae/vecset_eff256_%j.out
#SBATCH --error=output/ae/vecset_eff256_%j.err
#SBATCH --partition=gh
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=72
#SBATCH --time=48:00:00
#SBATCH --account=ASC25062
#SBATCH --mail-type=ALL
#SBATCH --mail-user=shashank.gupta@utexas.edu

set -eu

module purge
module load gcc/14.2.0 cuda/12.8 openmpi/5.0.5

source /home1/09030/shngt/work/miniconda3/etc/profile.d/conda.sh
conda activate vedit

cd /scratch/09030/shngt/3d_joint_rep/hybrid-gen/vecset

# ── Distributed setup ─────────────────────────────────────────────────────────
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_PORT=29500

echo "=== Job $SLURM_JOB_ID | Nodes: $SLURM_JOB_NODELIST ==="
echo "=== MASTER: $MASTER_ADDR:$MASTER_PORT | World size: $SLURM_NNODES ==="

# ── Launch ────────────────────────────────────────────────────────────────────
# Each gh node has 1 H100 GPU; 4 nodes = 4 GPUs total.
# Effective batch = batch_size * accum_iter * world_size; config uses
# batch_size=8, accum_iter=8 → eff_batch=256 (matches original VecSetX).
srun torchrun \
    --nnodes=$SLURM_NNODES \
    --nproc_per_node=1 \
    --rdzv_id=$SLURM_JOB_ID \
    --rdzv_backend=c10d \
    --rdzv_endpoint=$MASTER_ADDR:$MASTER_PORT \
    train.py ${1:?Usage: sbatch submit_vecset_4gpu_eff256.sh <config.yaml>}
