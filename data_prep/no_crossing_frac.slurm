#!/bin/bash
#SBATCH -J nocross
#SBATCH -p gpu
#SBATCH -A MCB26056
#SBATCH -N 1
#SBATCH --gres=gpu:4
#SBATCH -t 00:30:00
#SBATCH -o logs/%x_%j.out
# Per-shape no-crossing fraction of the SDF labels on the val split (data_prep/no_crossing_frac.py), 1 shard/GPU.
#   sbatch data_prep/no_crossing_frac.slurm            # from the repo root
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
OUT=${OUT:-crossdecode_reimpl/output/analysis/no_crossing}
LIMIT=${LIMIT:-0}
export OMP_NUM_THREADS=1
pids=()
for g in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$g .venv/bin/python -W ignore data_prep/no_crossing_frac.py --shard $g/4 --out $OUT --limit $LIMIT \
    > logs/nocross_shard$g.log 2>&1 &
  pids+=($!)
done
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
grep -h "done:" logs/nocross_shard*.log; exit $rc
