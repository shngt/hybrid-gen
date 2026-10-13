#!/bin/bash
#SBATCH -J gennvf
#SBATCH -p gg
#SBATCH -A ASC26034
#SBATCH -N 1 -n 1 -t 01:30:00
#SBATCH -o /scratch/09030/shngt/3d_joint_rep/hybrid-gen/crossdecode_reimpl/_gennvf.out
#SBATCH -e /scratch/09030/shngt/3d_joint_rep/hybrid-gen/crossdecode_reimpl/_gennvf.out
source /home1/09030/shngt/work/miniconda3/etc/profile.d/conda.sh; conda activate vedit
cd /scratch/09030/shngt/3d_joint_rep/hybrid-gen/crossdecode_reimpl
export OMP_NUM_THREADS=1 NPROC=140
python gen_nvf_points.py
