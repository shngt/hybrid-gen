#!/bin/bash
#SBATCH --job-name=xdec
#SBATCH --output=output/xdec_%j.out
#SBATCH --error=output/xdec_%j.err
#SBATCH --partition=gh
#SBATCH --nodes=8
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=72
#SBATCH --time=12:00:00
#SBATCH --account=ASC25062
#SBATCH --mail-type=ALL
#SBATCH --mail-user=shashank.gupta@utexas.edu

# Usage: sbatch submit_crossdecode.sh <target_mode:sdf|patch> <source_ckpt> <out_name>
# eff batch = 16 * 1 * 8 = 128 -> lr 2.5e-5 (matches their patch/joint runs).
set -eu

TARGET_MODE=${1:?target_mode (sdf|patch)}
SOURCE_CKPT=${2:?source checkpoint path}
OUT_NAME=${3:?output name}

module purge
module load gcc/14.2.0 cuda/12.8 openmpi/5.0.5
source /home1/09030/shngt/work/miniconda3/etc/profile.d/conda.sh
conda activate vedit
cd /scratch/09030/shngt/3d_joint_rep/hybrid-gen/crossdecode_reimpl

export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_PORT=29501
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "=== Job $SLURM_JOB_ID | target=$TARGET_MODE | source=$SOURCE_CKPT ==="

srun torchrun \
    --nnodes=$SLURM_NNODES --nproc_per_node=1 \
    --rdzv_id=$SLURM_JOB_ID --rdzv_backend=c10d \
    --rdzv_endpoint=$MASTER_ADDR:$MASTER_PORT \
    crossdecode.py \
        --target_mode "$TARGET_MODE" \
        --source_ckpt "$SOURCE_CKPT" \
        --output_dir output/"$OUT_NAME" \
        --log_dir output/"$OUT_NAME" \
        --batch_size 16 --epochs 200 --blr 5e-5 --warmup_epochs 5 \
        --num_workers 24 --clip_grad 1
