#!/bin/bash
#SBATCH -J diagnorm
#SBATCH -p gh-dev
#SBATCH -A ASC26048
#SBATCH -N 1 -n 1 -t 00:15:00
#SBATCH -o /scratch/09030/shngt/3d_joint_rep/hybrid-gen/crossdecode_reimpl/_diagnorm.out
#SBATCH -e /scratch/09030/shngt/3d_joint_rep/hybrid-gen/crossdecode_reimpl/_diagnorm.out
set -e
source /home1/09030/shngt/work/miniconda3/etc/profile.d/conda.sh; conda activate vedit
cd /scratch/09030/shngt/3d_joint_rep/hybrid-gen/crossdecode_reimpl
unset RANK WORLD_SIZE LOCAL_RANK SLURM_PROCID
export PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=0
python _diag_normal.py
