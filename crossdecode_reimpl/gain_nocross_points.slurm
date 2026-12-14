#!/bin/bash
#SBATCH -J gain_ncpts
#SBATCH -p gpu
#SBATCH -A MCB26056
#SBATCH -N 1
#SBATCH --gres=gpu:4
#SBATCH -t 01:00:00
#SBATCH -o logs/%x_%j.out
# Gain split by no-crossing fraction (crossdecode_reimpl/gain_nocross_points.py), 1 shard per GPU, then summary.
#   sbatch crossdecode_reimpl/gain_nocross.slurm          # from the repo root
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}/crossdecode_reimpl"
OUT=${OUT:-output/analysis/gain_nocross_points}; LIMIT=${LIMIT:-0}
pids=()
for g in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$g ../.venv/bin/python -W ignore gain_nocross_points.py run --shard $g/4 --out $OUT --limit $LIMIT \
    > ../logs/gain_ncpts_shard$g.log 2>&1 &
  pids+=($!)
done
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
grep -h "done:\|Error\|error" ../logs/gain_ncpts_shard*.log || true
../.venv/bin/python -W ignore gain_nocross_points.py summarize --out $OUT
exit $rc
