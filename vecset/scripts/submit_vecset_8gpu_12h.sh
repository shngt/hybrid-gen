#!/bin/bash
#SBATCH --job-name=vecset_8gpu
#SBATCH --output=output/ae/vecset_8gpu_%j.out
#SBATCH --error=output/ae/vecset_8gpu_%j.err
#SBATCH --partition=gh
#SBATCH --nodes=8
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=72
#SBATCH --time=12:00:00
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
# Each gh node has 1 H100 GPU; 8 nodes = 8 GPUs.
# With config batch_size=8 and accum_iter override=4: eff_batch = 8*4*8 = 256.
srun torchrun \
    --nnodes=$SLURM_NNODES \
    --nproc_per_node=1 \
    --rdzv_id=$SLURM_JOB_ID \
    --rdzv_backend=c10d \
    --rdzv_endpoint=$MASTER_ADDR:$MASTER_PORT \
    train.py ${1:?Usage: sbatch submit_vecset_8gpu_12h.sh <config.yaml> [extra overrides...]} "${@:2}" train.accum_iter=4
