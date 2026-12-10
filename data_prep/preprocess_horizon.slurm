#!/bin/bash
#SBATCH -J sdf_prep
#SBATCH -p gpu
#SBATCH -A MCB26056
#SBATCH -N 1
#SBATCH --gres=gpu:4
#SBATCH -t 01:00:00
#SBATCH -o logs/%x_%j.out
# Regenerate shapenet_v2_sdf on Horizon (MIGRATION_horizon.md Step 2) on one node: one shard per GPU.
# Measured 2026-12-10: ~0.19 s/shape per GPU (GPU-SDF bound; CPU workers keep up easily)
#   -> 52,472 shapes ~ 2.8 GPU-h ~ 42 min on 4 GPUs.
# Resumable: finished files are skipped, so if it hits the time limit just resubmit.
#   mkdir -p logs && sbatch data_prep/preprocess_horizon.slurm        # from the repo root
# Test on an interactive GPU node: LIMIT=2 OUT=/tmp/x bash data_prep/preprocess_horizon.slurm
set -euo pipefail

GPUS=${GPUS:-4}
WORKERS=${WORKERS:-32}                       # CPU workers per shard (144 cores / 4 GPUs)
ZIP_DIR=${ZIP_DIR:-$SCRATCH/shapenetcore}
OUT=${OUT:-$SCRATCH/rotsync/shapenet_v2_sdf}
LIMIT=${LIMIT:-0}
LOGDIR=${LOGDIR:-logs}

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p "$LOGDIR"
PY=.venv/bin/python                          # the uv env directly; `uv run` could re-sync/rebuild mid-job
export OMP_NUM_THREADS=1
echo "$(date) $(hostname): $GPUS shards -> $OUT"

pids=()
for g in $(seq 0 $((GPUS - 1))); do
    CUDA_VISIBLE_DEVICES=$g $PY -W ignore data_prep/preprocess_shapenetcore.py \
        --zip_dir "$ZIP_DIR" --out "$OUT" --shard "$g/$GPUS" --workers "$WORKERS" --limit "$LIMIT" \
        > "$LOGDIR/sdf_prep_shard${g}of${GPUS}.log" 2>&1 &
    pids+=($!)
done
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
grep -h "done:" "$LOGDIR"/sdf_prep_shard*of${GPUS}.log || true
echo "$(date) exit $rc"
exit $rc
