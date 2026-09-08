#!/bin/bash
# Plain (non-SLURM) eval runner for interactive node c611-141.
# PointNet vs VecSet on the common-clean 477 split, MC 128^3, one metric.
set -eu
source /home1/09030/shngt/work/miniconda3/etc/profile.d/conda.sh
conda activate vedit
cd /scratch/09030/shngt/3d_joint_rep/hybrid-gen/vecset

CSV=/scratch/09030/shngt/3d_joint_rep/data/shapenet_npz_spher/shapenet_val_common_clean.csv
RES=128

run() {
  cfg=$1; ep=$2
  echo "===== EVAL $cfg (ep$ep) @ $(date +%H:%M:%S) ====="
  python eval/evaluate.py "configs/$cfg.yaml" \
      "resume=output/ae/$cfg/checkpoint-$ep.pth" \
      --val-csv "$CSV" --mesh-resolution $RES --n-points 8192
}

run pointnet_full_sdf_spher   149
run pointnet_full_pc_spher    149
run pointnet_full_both_spher  149
run vecset_full_sdf_reimpl1k  200
run vecset_full_pc_reimpl1k   200
run vecset_full_both_reimpl1k 200
echo "ALL EVALS DONE @ $(date +%H:%M:%S)"
