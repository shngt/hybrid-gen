#!/bin/bash
#SBATCH --job-name=vecset_8gpu
#SBATCH --output=output/ae/vecset_8gpu_%j.out
#SBATCH --error=output/ae/vecset_8gpu_%j.err
#SBATCH --partition=gh
#SBATCH --nodes=8
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=72
#SBATCH --time=48:00:00
#SBATCH --account=ASC25062
#SBATCH --mail-type=ALL
#SBATCH --mail-user=shashank.gupta@utexas.edu

# 8-node (8x GH200) launcher that does NOT override accum_iter — the config's
# batch_size/accum_iter are used verbatim so effective batch = batch * accum * 8.
# Used for the reimpl-aligned 1000-epoch reproduction runs (accum_iter=1).
set -eu

module purge
module load gcc/14.2.0 cuda/12.8 openmpi/5.0.5

source /home1/09030/shngt/work/miniconda3/etc/profile.d/conda.sh
conda activate vedit

cd /scratch/09030/shngt/3d_joint_rep/hybrid-gen/vecset

export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_PORT=29500
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "=== Job $SLURM_JOB_ID | Nodes: $SLURM_JOB_NODELIST ==="
echo "=== MASTER: $MASTER_ADDR:$MASTER_PORT | World size: $SLURM_NNODES ==="

srun torchrun \
    --nnodes=$SLURM_NNODES \
    --nproc_per_node=1 \
    --rdzv_id=$SLURM_JOB_ID \
    --rdzv_backend=c10d \
    --rdzv_endpoint=$MASTER_ADDR:$MASTER_PORT \
    train.py ${1:?Usage: sbatch submit_vecset_8gpu_48h.sh <config.yaml> [overrides...]} "${@:2}"
