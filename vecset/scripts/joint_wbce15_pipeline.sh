#!/bin/bash
# Waits for chairs_both_dcgan_wbce15 training to reach checkpoint-999, then bins
# all three heads and runs the calibrated solo-vs-joint comparison. Self-contained
# so results land on disk regardless of session state. Writes a DONE marker.
set -e
cd /mnt/LIVELAB_NAS/shashank/3d_joint_rep/VecSetX/vecset
source ~/miniconda3/etc/profile.d/conda.sh; conda activate vecset

CKPT=output/ae/chairs_both_dcgan_wbce15/checkpoint-999.pth
OUT=output/ae/analysis/failure_bins_joint_wbce15
RES=output/ae/analysis/joint_wbce15_pipeline_results.txt

echo "[pipeline] waiting for $CKPT ..." > $RES
until [ -f "$CKPT" ]; do sleep 300; done
echo "[pipeline] checkpoint found $(date)" >> $RES

mkdir -p $OUT
python scripts/failure_bin_analysis.py configs/chairs_both_dcgan_wbce15.yaml --rep pc  --out $OUT  >> $RES 2>&1
python scripts/failure_bin_analysis.py configs/chairs_both_dcgan_wbce15.yaml --rep occ --out $OUT  >> $RES 2>&1
python scripts/failure_bin_analysis.py configs/chairs_both_dcgan_wbce15.yaml --rep sdf --out $OUT --mesh-resolution 256 >> $RES 2>&1

echo "===== CALIBRATED SOLO vs JOINT COMPARISON =====" >> $RES
python scripts/compare_solo_vs_joint_wbce15.py >> $RES 2>&1
echo "PIPELINE_DONE" >> $RES
touch output/ae/analysis/joint_wbce15_pipeline.DONE
