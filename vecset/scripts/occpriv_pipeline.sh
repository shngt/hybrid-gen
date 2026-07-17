#!/bin/bash
set -e; cd /mnt/LIVELAB_NAS/shashank/3d_joint_rep/VecSetX/vecset
source ~/miniconda3/etc/profile.d/conda.sh; conda activate vecset
RES=output/ae/analysis/occpriv_results.txt; echo "waiting..." > $RES
until [ -f output/ae/chairs_both_dcgan_wbce15_occpriv32/checkpoint-999.pth ]; do sleep 300; done
OUT=output/ae/analysis/failure_bins_occpriv32; mkdir -p $OUT
CFG=configs/chairs_both_dcgan_wbce15_occpriv32.yaml
python scripts/failure_bin_analysis.py $CFG --rep pc  --out $OUT >> $RES 2>&1
python scripts/failure_bin_analysis.py $CFG --rep occ --out $OUT >> $RES 2>&1
python scripts/failure_bin_analysis.py $CFG --rep sdf --out $OUT --mesh-resolution 256 >> $RES 2>&1
echo "===== OCC-PRIVATE-DIM COMPARISON =====" >> $RES
python scripts/compare_occpriv.py >> $RES 2>&1
echo "OCCPRIV_DONE" >> $RES; touch output/ae/analysis/occpriv.DONE
