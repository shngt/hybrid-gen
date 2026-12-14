#!/bin/bash
#SBATCH -J evl50
#SBATCH -p gpu
#SBATCH -A MCB26056
#SBATCH -N 1
#SBATCH --gres=gpu:4
#SBATCH -t 04:00:00
#SBATCH -o logs/%x_%j.out
# Chamfer / F-score over the last 50 checkpoints of each AdamW run (crossdecode_reimpl/eval_last50.py), 1 shard per GPU.
#   sbatch crossdecode_reimpl/eval_last50.slurm      # from the repo root; knobs: OUT N_SHAPES RES RUNS EPOCHS
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}/crossdecode_reimpl"
OUT=${OUT:-output/analysis/eval_last50}; N_SHAPES=${N_SHAPES:-200}; RES=${RES:-128}; RUNS=${RUNS:-}
pids=()
for g in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$g ../.venv/bin/python -W ignore eval_last50.py run --shard $g/4 --out $OUT \
    --n_shapes $N_SHAPES --res $RES --runs "$RUNS" --epochs "${EPOCHS:-}" > ../logs/evl50_${SLURM_JOB_ID}_shard$g.log 2>&1 &
  pids+=($!)
done
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
../.venv/bin/python -W ignore eval_last50.py summarize --out $OUT
exit $rc
