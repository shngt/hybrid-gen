#!/bin/bash
#SBATCH -J v2sdf_gb
#SBATCH -p gb
#SBATCH -A ASC26048
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH -t 12:00:00
#SBATCH -o /scratch/09030/shngt/3d_joint_rep/hybrid-gen/crossdecode_reimpl/output/shp_v2_sdf1/slurm_%j.out
#SBATCH -e /scratch/09030/shngt/3d_joint_rep/hybrid-gen/crossdecode_reimpl/output/shp_v2_sdf1/slurm_%j.err
# SDF-only VecSet on shapenet_v2_sdf (new data, seeded-shuffle split), shp1 recipe.
# 1 gb node = 4x GB200(189G); batch 64 x 4 GPU = effective 256 (blr 5e-5 -> lr 5e-5).
# gb caps at 12h/job -> AUTO-RESUMES from newest checkpoint each submission.
set -eu
source /home1/09030/shngt/work/miniconda3/etc/profile.d/conda.sh
conda activate vedit
cd /scratch/09030/shngt/3d_joint_rep/hybrid-gen/crossdecode_reimpl

OUT=/scratch/09030/shngt/3d_joint_rep/hybrid-gen/crossdecode_reimpl/output/shp_v2_sdf1
DATA=/scratch/09030/shngt/rotsync/shapenet_v2_sdf
mkdir -p $OUT

# auto-resume: newest checkpoint-*.pth if any
RESUME=""
LATEST=$(ls -1v $OUT/checkpoint-*.pth 2>/dev/null | tail -1 || true)
[ -n "${LATEST:-}" ] && RESUME="--resume $LATEST"
echo "$(date +%T) launching  resume='${RESUME:-<fresh>}'"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MASTER_PORT=29500

torchrun --standalone --nproc_per_node=4 \
    main_ae.py \
        --model point_vec1024x32_dim1024_depth24_nb \
        --mode sdf \
        --data_path $DATA \
        --output_dir $OUT --log_dir $OUT \
        --num_workers 32 \
        --point_cloud_size 8192 \
        --batch_size 64 \
        --accum_iter 1 \
        --epochs 1000 \
        --blr 5e-5 \
        --warmup_epochs 5 \
        --clip_grad 1 \
        $RESUME
echo "$(date +%T) chunk done"
