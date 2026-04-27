#!/bin/bash
# Single-GPU training launcher.
#
# Usage:
#   bash scripts/launch.sh <config.yaml> [key=value overrides...]
#
# Default: train.accum_iter=32 (override by passing train.accum_iter=N).
# User overrides take precedence over the default.
#
# Flash-Attention runs: set VECSET_ATTN_BACKEND=flash_attn before calling;
# the script will auto-apply the required LD_PRELOAD.
#   VECSET_ATTN_BACKEND=flash_attn bash scripts/launch.sh \
#       configs/vecset_full_sdf_ld32_flashattn_lowlr.yaml train.epochs=1000

set -euo pipefail

CONFIG="${1:?Usage: bash scripts/launch.sh <config.yaml> [overrides...]}"
shift

cd /scratch/09030/shngt/3d_joint_rep/hybrid-gen/vecset
source /home1/09030/shngt/work/miniconda3/etc/profile.d/conda.sh
conda activate vedit

if [[ "${VECSET_ATTN_BACKEND:-}" == "flash_attn" ]]; then
    export LD_PRELOAD="${CONDA_PREFIX}/lib/libstdc++.so.6"
fi

exec python train.py "$CONFIG" train.accum_iter=32 "$@"
