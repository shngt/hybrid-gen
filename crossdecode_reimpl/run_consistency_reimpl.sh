#!/bin/bash
set -eu
source /home1/09030/shngt/work/miniconda3/etc/profile.d/conda.sh
conda activate vedit
cd /scratch/09030/shngt/3d_joint_rep/hybrid-gen/crossdecode_reimpl
CK=/scratch/09034/sp53252/hygen/vecset/output
mkdir -p output

echo "===== SEPARATE: shp1(SDF ep765) + patch1(patch ep235) @ $(date +%H:%M:%S) ====="
python consistency_reimpl.py --mode separate \
    --sdf_ckpt   $CK/shp1/checkpoint-765.pth \
    --patch_ckpt $CK/patch1/checkpoint-235.pth \
    --out output/consistency_reimpl_separate.json

echo "===== JOINT: joint_nocon(ep730) @ $(date +%H:%M:%S) ====="
python consistency_reimpl.py --mode joint \
    --joint_ckpt $CK/joint_nocon/checkpoint-730.pth \
    --out output/consistency_reimpl_joint.json

echo "ALL REIMPL CONSISTENCY DONE @ $(date +%H:%M:%S)"
