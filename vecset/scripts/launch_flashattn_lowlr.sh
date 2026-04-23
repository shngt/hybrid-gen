#!/bin/bash
cd /scratch/09030/shngt/3d_joint_rep/hybrid-gen/vecset
source /home1/09030/shngt/work/miniconda3/etc/profile.d/conda.sh
conda activate vedit
export LD_PRELOAD=$CONDA_PREFIX/lib/libstdc++.so.6
export VECSET_ATTN_BACKEND=flash_attn
exec python train.py configs/vecset_full_sdf_ld32_flashattn_lowlr.yaml \
  train.accum_iter=32 train.epochs=100
