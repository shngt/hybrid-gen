#!/bin/bash
cd /scratch/09030/shngt/3d_joint_rep/hybrid-gen/vecset
source /home1/09030/shngt/work/miniconda3/etc/profile.d/conda.sh
conda activate vedit
exec python train.py configs/vecset_full_sdf_ld32_noeik_lowlr.yaml \
  train.accum_iter=32 train.epochs=100
