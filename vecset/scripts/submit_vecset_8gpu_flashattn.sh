#!/bin/bash
#SBATCH --job-name=v8_flashattn
#SBATCH --output=output/ae/vecset_8gpu_flashattn_%j.out
#SBATCH --error=output/ae/vecset_8gpu_flashattn_%j.err
#SBATCH --partition=gh
#SBATCH --nodes=8
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=72
#SBATCH --time=24:00:00
#SBATCH --account=ASC25062
#SBATCH --mail-type=ALL
#SBATCH --mail-user=shashank.gupta@utexas.edu

set -eu

module purge
module load gcc/14.2.0 cuda/12.8 openmpi/5.0.5

source /home1/09030/shngt/work/miniconda3/etc/profile.d/conda.sh
conda activate vedit

cd /scratch/09030/shngt/3d_joint_rep/hybrid-gen/vecset

export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_PORT=29500

# flash_attn requires the conda-provided libstdc++ to avoid GLIBCXX_3.4.32 error.
export LD_PRELOAD="$CONDA_PREFIX/lib/libstdc++.so.6"
export VECSET_ATTN_BACKEND=flash_attn

echo "=== Job $SLURM_JOB_ID | Nodes: $SLURM_JOB_NODELIST ==="
echo "=== MASTER: $MASTER_ADDR:$MASTER_PORT | World size: $SLURM_NNODES ==="
echo "=== VECSET_ATTN_BACKEND=$VECSET_ATTN_BACKEND ==="

# eff_batch = batch_size(8) * accum(4) * GPUs(8) = 256
# Pass env vars explicitly to every rank via --export=ALL (default, but explicit).
srun --export=ALL torchrun \
    --nnodes=$SLURM_NNODES \
    --nproc_per_node=1 \
    --rdzv_id=$SLURM_JOB_ID \
    --rdzv_backend=c10d \
    --rdzv_endpoint=$MASTER_ADDR:$MASTER_PORT \
    train.py configs/vecset_full_sdf_ld32_flashattn_lowlr.yaml \
    train.accum_iter=4 \
    train.save_every=25 \
    output_dir=output/ae/vecset_full_sdf_ld32_flashattn_lowlr_8gpu \
    log_dir=output/ae/vecset_full_sdf_ld32_flashattn_lowlr_8gpu
