#!/bin/bash
#SBATCH -J vdthinb
#SBATCH -p gh-dev
#SBATCH -A ASC26048
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 01:00:00
#SBATCH -o /scratch/09030/shngt/3d_joint_rep/hybrid-gen/crossdecode_reimpl/output/vdthinb_%j.out
#SBATCH -e /scratch/09030/shngt/3d_joint_rep/hybrid-gen/crossdecode_reimpl/output/vdthinb_%j.out
set -e
source /home1/09030/shngt/work/miniconda3/etc/profile.d/conda.sh
conda activate vedit
cd /scratch/09030/shngt/3d_joint_rep/hybrid-gen/crossdecode_reimpl
CUDA_VISIBLE_DEVICES=0 python visual_decode_thinbench.py
