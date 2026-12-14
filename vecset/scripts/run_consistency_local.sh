#!/bin/bash
# PC<->SDF inter-decoder consistency: separate vs joint, PointNet, common-clean split.
# Metric (both): chamfer_l2sq(PC-decoder points, SDF-mesh surface points), x10^3.
set -eu
source /home1/09030/shngt/work/miniconda3/etc/profile.d/conda.sh
conda activate vedit
cd /scratch/09030/shngt/3d_joint_rep/hybrid-gen/vecset

CSV=/scratch/09030/shngt/3d_joint_rep/data/shapenet_npz_spher/shapenet_val_common_clean.csv
AE=output/ae

echo "===== SEPARATE: PC-only vs SDF-only (independently trained) @ $(date +%H:%M:%S) ====="
python eval/eval_cross_consistency.py \
    --sdf_config configs/pointnet_full_sdf_spher.yaml --sdf_ckpt $AE/pointnet_full_sdf_spher/checkpoint-149.pth \
    --pc_config  configs/pointnet_full_pc_spher.yaml  --pc_ckpt  $AE/pointnet_full_pc_spher/checkpoint-149.pth \
    --resolution 128 --n_points 8192 --val_csv "$CSV" \
    --output_dir $AE/consistency_pointnet_separate

echo "===== JOINT: both-model PC head vs its own SDF head @ $(date +%H:%M:%S) ====="
python eval/eval_consistency.py \
    --ae_config configs/pointnet_full_both_spher.yaml --ae_ckpt $AE/pointnet_full_both_spher/checkpoint-149.pth \
    --source encode --resolution 128 --n_points 8192 --val_csv "$CSV" \
    --output_dir $AE/consistency_pointnet_joint

echo "ALL CONSISTENCY DONE @ $(date +%H:%M:%S)"
