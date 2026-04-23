#!/bin/bash
#SBATCH --job-name=eval_vecset_compare
#SBATCH --output=output/ae/eval_compare_%j.out
#SBATCH --error=output/ae/eval_compare_%j.err
#SBATCH --partition=gh-dev
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --time=2:00:00
#SBATCH --account=ASC25062

DATA=/scratch/09030/shngt/3d_joint_rep/data/shapenet_npz

cd /scratch/09030/shngt/3d_joint_rep/hybrid-gen/vecset

# Activate environment
source activate vecset 2>/dev/null || conda activate vecset

echo "=== Evaluating ORIGINAL VecSetX checkpoint ==="
python eval/eval_original_vecset.py \
    --ckpt /scratch/09034/sp53252/VecSetX/vecset/ckpts/point_vec1024x32_dim1024_depth24_sdf_nb/checkpoint-110.pth \
    --their_data /scratch/09034/sp53252/VecSetX/chair_data \
    --our_val_csv ${DATA}/shapenet_val.csv \
    --resolution 256 --n_points 8192 \
    --output output/ae/eval_original_vecset_r256.json

echo ""
echo "=== Evaluating OUR vecset_patch_sdf checkpoint ==="
python eval/evaluate_mesh.py configs/vecset_patch_sdf.yaml \
    data.folder=${DATA} \
    resume=output/ae/vecset_patch_sdf/checkpoint-1530.pth \
    --resolution 256 --n_points 8192 --split val

echo ""
echo "=== Evaluating OUR vecset_patch_both checkpoint (SDF head) ==="
python eval/evaluate_mesh.py configs/vecset_patch_both.yaml \
    data.folder=${DATA} \
    resume=output/ae/vecset_patch_both/checkpoint-1530.pth \
    --resolution 256 --n_points 8192 --split val

echo ""
echo "Done. Compare the JSON outputs in output/ae/"
