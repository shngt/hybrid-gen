#!/bin/bash
# Waits for the three manifold-interp trainings (1x/2x/4x) to reach checkpoint-999,
# bins each (sdf/pc/occ), then runs compare_manifold.py. Self-contained + detached.
set -e
cd /mnt/LIVELAB_NAS/shashank/3d_joint_rep/VecSetX/vecset
source ~/miniconda3/etc/profile.d/conda.sh; conda activate vecset
RES=output/ae/analysis/manifold_pipeline_results.txt
echo "[pipeline] waiting for 1x/2x/4x checkpoint-999 ..." > $RES
for M in 1 2 4; do
  until [ -f output/ae/chairs_both_dcgan_wbce15_manifoldinterp${M}x/checkpoint-999.pth ]; do sleep 300; done
  echo "[pipeline] ${M}x checkpoint found $(date)" >> $RES
done
for M in 1 2 4; do
  OUT=output/ae/analysis/failure_bins_manifold${M}x
  mkdir -p $OUT
  CFG=configs/chairs_both_dcgan_wbce15_manifoldinterp${M}x.yaml
  python scripts/failure_bin_analysis.py $CFG --rep pc  --out $OUT >> $RES 2>&1
  python scripts/failure_bin_analysis.py $CFG --rep occ --out $OUT >> $RES 2>&1
  python scripts/failure_bin_analysis.py $CFG --rep sdf --out $OUT --mesh-resolution 256 >> $RES 2>&1
done
echo "===== MANIFOLD 1x/2x/4x COMPARISON =====" >> $RES
python scripts/compare_manifold.py >> $RES 2>&1
echo "MANIFOLD_PIPELINE_DONE" >> $RES
touch output/ae/analysis/manifold_pipeline.DONE
