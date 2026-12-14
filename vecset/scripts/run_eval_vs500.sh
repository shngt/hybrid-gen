#!/bin/bash
# Eval the 3 VecSet reimpl1k checkpoints at ep500 (common-clean 477, MC 128^3).
# Same harness/split/metric as the ep200 snapshot -> directly comparable.
set -eu
source /home1/09030/shngt/work/miniconda3/etc/profile.d/conda.sh
conda activate vedit
cd /scratch/09030/shngt/3d_joint_rep/hybrid-gen/vecset
CSV=/scratch/09030/shngt/3d_joint_rep/data/shapenet_npz_spher/shapenet_val_common_clean.csv
for c in sdf pc both; do
  cfg=vecset_full_${c}_reimpl1k
  echo "===== EVAL $cfg ep500 @ $(date +%H:%M:%S) ====="
  python eval/evaluate.py configs/$cfg.yaml \
      resume=output/ae/$cfg/checkpoint-500.pth \
      --val-csv "$CSV" --mesh-resolution 128 --n-points 8192
done
echo "ALL VS500 EVALS DONE @ $(date +%H:%M:%S)"
