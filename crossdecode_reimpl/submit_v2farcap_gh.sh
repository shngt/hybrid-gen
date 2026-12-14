#!/bin/bash
#SBATCH -J v2farcap_gh
#SBATCH -p gh
#SBATCH -A ASC26048
#SBATCH -N 8
#SBATCH --ntasks-per-node=1
#SBATCH -t 48:00:00
#SBATCH -o /scratch/09030/shngt/3d_joint_rep/hybrid-gen/crossdecode_reimpl/output/joint_pc_farcap_v1/slurm_%j.out
#SBATCH -e /scratch/09030/shngt/3d_joint_rep/hybrid-gen/crossdecode_reimpl/output/joint_pc_farcap_v1/slurm_%j.err
# SDF-only VecSet on shapenet_v2_sdf (new data, seeded-shuffle split), shp1 recipe.
# 8x GH200; batch 16 x accum 2 x 8 GPU = effective 256 (blr 5e-5 -> lr 5e-5).
# qgh caps at 48h -> AUTO-RESUMES from newest checkpoint each submission.
set -eu
source /home1/09030/shngt/work/miniconda3/etc/profile.d/conda.sh
conda activate vedit
cd /scratch/09030/shngt/3d_joint_rep/hybrid-gen/crossdecode_reimpl

OUT=/scratch/09030/shngt/3d_joint_rep/hybrid-gen/crossdecode_reimpl/output/joint_pc_farcap_v1
DATA=/scratch/09030/shngt/rotsync/shapenet_v2_sdf
mkdir -p $OUT

RESUME=""
LATEST=$(ls -1v $OUT/checkpoint-*.pth 2>/dev/null | tail -1 || true)
[ -n "${LATEST:-}" ] && RESUME="--resume $LATEST"
echo "$(date +%T) launching on $SLURM_NNODES nodes  resume='${RESUME:-<fresh>}'"

export MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
export MASTER_PORT=29500
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

srun --ntasks=$SLURM_NNODES --ntasks-per-node=1 \
    torchrun \
        --nproc_per_node=1 \
        --nnodes=$SLURM_NNODES \
        --rdzv_id=$SLURM_JOB_ID \
        --rdzv_backend=c10d \
        --rdzv_endpoint=$MASTER_ADDR:$MASTER_PORT \
    main_ae.py \
        --model point_vec1024x32_dim1024_depth24_nb_joint_pc \
        --mode joint_pc \
        --data_path $DATA \
        --output_dir $OUT --log_dir $OUT \
        --num_workers 24 \
        --point_cloud_size 8192 \
        --batch_size 16 \
        --accum_iter 2 \
        --epochs 1000 \
        --blr 5e-5 \
        --warmup_epochs 5 \
        --clip_grad 1 --pc_far_cap 0.25 \
        $RESUME
echo "$(date +%T) chunk done"
