#!/bin/bash
set -e; cd /mnt/LIVELAB_NAS/shashank/3d_joint_rep/VecSetX/vecset
source ~/miniconda3/etc/profile.d/conda.sh; conda activate vecset
RES=output/ae/analysis/sdfocc_nonorm_results.txt
echo "waiting..." > $RES
until [ -f output/ae/chairs_sdf_occ_nonorm_wbce15/checkpoint-999.pth ]; do sleep 300; done
OUT=output/ae/analysis/failure_bins_sdfocc_nonorm; mkdir -p $OUT
python scripts/failure_bin_analysis.py configs/chairs_sdf_occ_nonorm_wbce15.yaml --rep occ --out $OUT >> $RES 2>&1
python scripts/failure_bin_analysis.py configs/chairs_sdf_occ_nonorm_wbce15.yaml --rep sdf --out $OUT --mesh-resolution 256 >> $RES 2>&1
echo "===== SDF REGULARIZER COMPARISON (no normals) =====" >> $RES
python scripts/compare_sdf_regularizers.py >> $RES 2>&1
echo "SDFOCC_NONORM_DONE" >> $RES; touch output/ae/analysis/sdfocc_nonorm.DONE
