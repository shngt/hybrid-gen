#!/bin/bash
#SBATCH -J wbbackfill
#SBATCH -p gh-dev
#SBATCH -A ASC26034
#SBATCH -N 1 -n 1 -t 00:40:00
#SBATCH -o /scratch/09030/shngt/3d_joint_rep/hybrid-gen/crossdecode_reimpl/_wbbackfill.out
#SBATCH -e /scratch/09030/shngt/3d_joint_rep/hybrid-gen/crossdecode_reimpl/_wbbackfill.out
source /home1/09030/shngt/work/miniconda3/etc/profile.d/conda.sh; conda activate vedit
cd /scratch/09030/shngt/3d_joint_rep/hybrid-gen/crossdecode_reimpl
export WANDB_DIR=/scratch/09030/shngt/3d_joint_rep/hybrid-gen/crossdecode_reimpl/output/_wandb
mkdir -p $WANDB_DIR
export WANDB_MODE=online
python backfill_wandb.py
