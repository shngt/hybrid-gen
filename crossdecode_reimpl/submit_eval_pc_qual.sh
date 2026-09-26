#!/bin/bash
#SBATCH -J pcqual
#SBATCH -p gh-dev
#SBATCH -A ASC26048
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 00:40:00
#SBATCH -o /scratch/09030/shngt/3d_joint_rep/hybrid-gen/crossdecode_reimpl/output/pc_v2_1/pcqual_%j.out
#SBATCH -e /scratch/09030/shngt/3d_joint_rep/hybrid-gen/crossdecode_reimpl/output/pc_v2_1/pcqual_%j.out
set -e
source /home1/09030/shngt/work/miniconda3/etc/profile.d/conda.sh
conda activate vedit
cd /scratch/09030/shngt/3d_joint_rep/hybrid-gen/crossdecode_reimpl
O=output/pc_v2_1
CKPT=$(ls -1v $O/checkpoint-*.pth | tail -1)
CUDA_VISIBLE_DEVICES=0 python eval_pc_qual.py --ckpt $CKPT \
    --n_shapes 6 --n_queries 120000 --out $O/pcqual_$(basename $CKPT .pth).png
