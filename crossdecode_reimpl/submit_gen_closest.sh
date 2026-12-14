#!/bin/bash
#SBATCH -J gen_closest
#SBATCH -p gg
#SBATCH -A ASC26048
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 08:00:00
#SBATCH -o /scratch/09030/shngt/3d_joint_rep/hybrid-gen/crossdecode_reimpl/output/gen_closest_%j.out
#SBATCH -e /scratch/09030/shngt/3d_joint_rep/hybrid-gen/crossdecode_reimpl/output/gen_closest_%j.out
set -e
source /home1/09030/shngt/work/miniconda3/etc/profile.d/conda.sh
conda activate vedit
cd /scratch/09030/shngt/3d_joint_rep/hybrid-gen/crossdecode_reimpl
export NPROC=96
python gen_closest_idx.py
