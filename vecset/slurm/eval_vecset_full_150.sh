#!/bin/bash
#SBATCH -J eval_vecset_full_150
#SBATCH -o slurm_outs/eval_vecset_full_150_%j.out
#SBATCH -e slurm_errs/eval_vecset_full_150_%j.err
#SBATCH -p gh
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 04:00:00
#SBATCH -A ASC25025

module load cuda/12.8
source ~/work/miniconda3/etc/profile.d/conda.sh
conda activate vedit

cd /scratch/09030/shngt/3d_joint_rep/hybrid-gen/vecset
mkdir -p slurm_outs slurm_errs

DATA=/scratch/09030/shngt/3d_joint_rep/data/shapenet_npz
EPOCH=150

echo "=== vecset_full_sdf @ ep${EPOCH} ==="
python eval/evaluate_mesh.py configs/vecset_full_sdf.yaml \
    data.folder=$DATA \
    resume=output/ae/vecset_full_sdf/checkpoint-${EPOCH}.pth

echo "=== vecset_full_sdf_ld32 @ ep${EPOCH} ==="
python eval/evaluate_mesh.py configs/vecset_full_sdf_ld32.yaml \
    data.folder=$DATA \
    resume=output/ae/vecset_full_sdf_ld32/checkpoint-${EPOCH}.pth

echo "=== vecset_full_both @ ep${EPOCH} ==="
python eval/evaluate_mesh.py configs/vecset_full_both.yaml \
    data.folder=$DATA \
    resume=output/ae/vecset_full_both/checkpoint-${EPOCH}.pth

echo "=== Done ==="
