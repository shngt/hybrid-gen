#!/bin/bash
# Re-evaluate all trained models with fixed evaluate_mesh.py
# SDF eval: marching cubes at 128³, 8192 surface points
# PC eval: direct decoder output, 8192 GT points
set -e

DATA=/mnt/LIVELAB_NAS/shashank/3d_joint_rep/data/shapenet_npz

MODELS=(
    "pointnet_sdf_1k"
    "pointnet_pc_1k"
    "pointnet_both"
    "pointnet_both_surfel_1k"
    "pointnet_both_surfel_crosscons_ramp"
    "pointnet_both_surfel_crosscons_unified"
    "pointnet_both_surfel_then_crosscons"
    "pointnet_both_surfel_then_crosscons_lc1"
    "pointnet_both_surfel_voxel"
)

for m in "${MODELS[@]}"; do
    cfg="output/ae/${m}/config.yaml"
    ckpt="output/ae/${m}/checkpoint-999.pth"
    echo ""
    echo "============================================================"
    echo "Evaluating: $m"
    echo "============================================================"
    python eval/evaluate_mesh.py "$cfg" \
        "data.folder=$DATA" \
        "resume=$ckpt" \
        --resolution 128 \
        --n_points 8192 \
        --split val
done

echo ""
echo "All evaluations complete."
