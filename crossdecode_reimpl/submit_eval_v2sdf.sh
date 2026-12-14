#!/bin/bash
#SBATCH -J eval_v2sdf
#SBATCH -p gh-dev
#SBATCH -A ASC26048
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 01:00:00
#SBATCH -o /scratch/09030/shngt/3d_joint_rep/hybrid-gen/crossdecode_reimpl/output/shp_v2_sdf1/eval_%j.out
#SBATCH -e /scratch/09030/shngt/3d_joint_rep/hybrid-gen/crossdecode_reimpl/output/shp_v2_sdf1/eval_%j.out
set -e
source /home1/09030/shngt/work/miniconda3/etc/profile.d/conda.sh
conda activate vedit
cd /scratch/09030/shngt/3d_joint_rep/hybrid-gen/crossdecode_reimpl
O=output/shp_v2_sdf1
CKPT=$(ls -1v $O/checkpoint-*.pth | tail -1)
echo "evaluating newest checkpoint: $CKPT"
CUDA_VISIBLE_DEVICES=0 python eval_v2sdf.py \
    --ckpt $CKPT --resolution 128 --n_points 8192 --max_shapes 300 \
    --out $O/eval_v2sdf_$(basename $CKPT .pth).json
