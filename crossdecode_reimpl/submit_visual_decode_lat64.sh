#!/bin/bash
#SBATCH -J vdecode
#SBATCH -p gh-dev
#SBATCH -A ASC26034
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 00:40:00
#SBATCH -o /scratch/09030/shngt/3d_joint_rep/hybrid-gen/crossdecode_reimpl/output/vdecode_%j.out
#SBATCH -e /scratch/09030/shngt/3d_joint_rep/hybrid-gen/crossdecode_reimpl/output/vdecode_%j.out
set -e
source /home1/09030/shngt/work/miniconda3/etc/profile.d/conda.sh
conda activate vedit
cd /scratch/09030/shngt/3d_joint_rep/hybrid-gen/crossdecode_reimpl
CUDA_VISIBLE_DEVICES=0 python visual_decode_lat64.py
