#!/bin/bash
#SBATCH -J patch_both
#SBATCH -o slurm_outs/patch_both_%j.out
#SBATCH -e slurm_errs/patch_both_%j.err
#SBATCH -p gh
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 48:00:00
#SBATCH -A ASC25025

module load cuda/12.8
source ~/work/miniconda3/etc/profile.d/conda.sh
conda activate vedit

cd /scratch/09030/shngt/3d_joint_rep/hybrid-gen/vecset
mkdir -p slurm_outs slurm_errs

DATA=/scratch/09030/shngt/3d_joint_rep/data/shapenet_npz

python train.py configs/vecset_patch_both.yaml \
    data.folder=$DATA
