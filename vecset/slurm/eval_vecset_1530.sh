#!/bin/bash
#SBATCH -J eval_vecset_1530
#SBATCH -o slurm_outs/eval_vecset_1530_%j.out
#SBATCH -e slurm_errs/eval_vecset_1530_%j.err
#SBATCH -p gh
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 02:00:00
#SBATCH -A ASC25025

module load cuda/12.8
source ~/work/miniconda3/etc/profile.d/conda.sh
conda activate vedit

cd /scratch/09030/shngt/3d_joint_rep/hybrid-gen/vecset
mkdir -p slurm_outs slurm_errs

DATA=/scratch/09030/shngt/3d_joint_rep/data/shapenet_npz
EPOCH=1530

echo "=== vecset_patch_sdf ==="
python eval/evaluate_mesh.py configs/vecset_patch_sdf.yaml \
    data.folder=$DATA \
    resume=output/ae/vecset_patch_sdf/checkpoint-${EPOCH}.pth

echo "=== vecset_patch_pc ==="
python eval/evaluate_mesh.py configs/vecset_patch_pc.yaml \
    data.folder=$DATA \
    resume=output/ae/vecset_patch_pc/checkpoint-${EPOCH}.pth

echo "=== vecset_patch_both ==="
python eval/evaluate_mesh.py configs/vecset_patch_both.yaml \
    data.folder=$DATA \
    resume=output/ae/vecset_patch_both/checkpoint-${EPOCH}.pth

echo "=== Done ==="
