#!/bin/bash
set -e; cd /mnt/LIVELAB_NAS/shashank/3d_joint_rep/VecSetX/vecset
source ~/miniconda3/etc/profile.d/conda.sh; conda activate vecset
RES=output/ae/analysis/nosdf_pipeline_results.txt
echo "[pipeline] waiting for nosdf checkpoint-999 ..." > $RES
until [ -f output/ae/chairs_both_dcgan_wbce15_nosdf/checkpoint-999.pth ]; do sleep 300; done
OUT=output/ae/analysis/failure_bins_nosdf; mkdir -p $OUT
python scripts/failure_bin_analysis.py configs/chairs_both_dcgan_wbce15_nosdf.yaml --rep pc  --out $OUT >> $RES 2>&1
python scripts/failure_bin_analysis.py configs/chairs_both_dcgan_wbce15_nosdf.yaml --rep occ --out $OUT >> $RES 2>&1
echo "===== 2x2 DECOMPOSITION =====" >> $RES
python scripts/compare_decomp.py >> $RES 2>&1
echo "NOSDF_PIPELINE_DONE" >> $RES; touch output/ae/analysis/nosdf_pipeline.DONE
