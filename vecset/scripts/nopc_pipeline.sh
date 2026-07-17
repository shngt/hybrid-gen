#!/bin/bash
set -e
cd /mnt/LIVELAB_NAS/shashank/3d_joint_rep/VecSetX/vecset
source ~/miniconda3/etc/profile.d/conda.sh; conda activate vecset
RES=output/ae/analysis/nopc_pipeline_results.txt
echo "[pipeline] waiting for chairs_both_dcgan_wbce15_nopc checkpoint-999 ..." > $RES
until [ -f output/ae/chairs_both_dcgan_wbce15_nopc/checkpoint-999.pth ]; do sleep 300; done
OUT=output/ae/analysis/failure_bins_nopc; mkdir -p $OUT
python scripts/failure_bin_analysis.py configs/chairs_both_dcgan_wbce15_nopc.yaml --rep occ --out $OUT >> $RES 2>&1
python scripts/failure_bin_analysis.py configs/chairs_both_dcgan_wbce15_nopc.yaml --rep sdf --out $OUT --mesh-resolution 256 >> $RES 2>&1
echo "===== SDF+occ (no PC) COMPARISON =====" >> $RES
python scripts/compare_nopc.py >> $RES 2>&1
echo "NOPC_PIPELINE_DONE" >> $RES
touch output/ae/analysis/nopc_pipeline.DONE
