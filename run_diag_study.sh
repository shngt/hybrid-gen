#!/bin/bash
# Occ-IoU diagnostic study — phased execution script.
# Run from the vecset/ directory.
#
# PHASE 1 (diagnostics, in priority order):
#   P1a  freeze-encoder probe     1 run × 500ep   ~6 GPU-hrs
#   P1b  GroupNorm occ decoder    1 run × 500ep   ~6 GPU-hrs
#   P1c  occ-only seeds 1,2       2 runs × 500ep  ~6 GPU-hrs each
#   P1d  triplet baseline seeds   2 runs × 500ep  ~6 GPU-hrs each
#
# PHASE 2 (λ_occ sweep, run after P1 to confirm H1 or not):
#   P2a..d  λ_occ ∈ {2,4,8,16}   4 runs × 500ep
#
# PHASE 3 (seed confirmation for best fix):
#   Create configs diag_triplet_fix_seed{0,1,2}.yaml based on Phase 2 winner,
#   then run 3 seeds × 500ep.
#
# Eval after each run:
#   python eval/evaluate.py configs/<name>.yaml \
#       resume=output/ae/<name>/checkpoint-499.pth --occ-resolution 64 --only occ
#
# Usage:
#   bash ../run_diag_study.sh P1a   # single phase
#   bash ../run_diag_study.sh P1    # all of phase 1
#   bash ../run_diag_study.sh P2    # λ_occ sweep
#   bash ../run_diag_study.sh eval  # run eval on all completed checkpoints

PY=${PY:-python}
set -euo pipefail

EVAL_CMD() {
  local name=$1
  local ckpt="output/ae/${name}/checkpoint-499.pth"
  [ -f "$ckpt" ] || ckpt="output/ae/${name}/checkpoint-999.pth"
  echo "$PY eval/evaluate.py configs/${name}.yaml resume=${ckpt} --occ-resolution 64 --only occ"
}

P1a=("$PY train.py configs/diag_freeze_enc_triplet.yaml")
P1b=("$PY train.py configs/diag_triplet_dcgan_gn.yaml")
P1c=(
  "$PY train.py configs/diag_occ_only_seed1.yaml"
  "$PY train.py configs/diag_occ_only_seed2.yaml"
)
P1d=(
  "$PY train.py configs/diag_triplet_baseline_seed1.yaml"
  "$PY train.py configs/diag_triplet_baseline_seed2.yaml"
)

P2=(
  "$PY train.py configs/diag_triplet_locc2.yaml"
  "$PY train.py configs/diag_triplet_locc4.yaml"
  "$PY train.py configs/diag_triplet_locc8.yaml"
  "$PY train.py configs/diag_triplet_locc16.yaml"
)

EVAL_ALL=(
  "$(EVAL_CMD diag_freeze_enc_triplet)"
  "$(EVAL_CMD diag_triplet_dcgan_gn)"
  "$(EVAL_CMD diag_occ_only_seed1)"
  "$(EVAL_CMD diag_occ_only_seed2)"
  "$(EVAL_CMD diag_triplet_baseline_seed1)"
  "$(EVAL_CMD diag_triplet_baseline_seed2)"
  "$(EVAL_CMD diag_triplet_locc2)"
  "$(EVAL_CMD diag_triplet_locc4)"
  "$(EVAL_CMD diag_triplet_locc8)"
  "$(EVAL_CMD diag_triplet_locc16)"
)

MODE=${1:-print}
case "$MODE" in
  print)
    echo "=== Phase 1 ==="; printf '%s\n' "${P1a[@]}" "${P1b[@]}" "${P1c[@]}" "${P1d[@]}"
    echo "=== Phase 2 ==="; printf '%s\n' "${P2[@]}"
    ;;
  P1a) for cmd in "${P1a[@]}"; do echo ">>> $cmd"; eval "$cmd"; done ;;
  P1b) for cmd in "${P1b[@]}"; do echo ">>> $cmd"; eval "$cmd"; done ;;
  P1c) for cmd in "${P1c[@]}"; do echo ">>> $cmd"; eval "$cmd"; done ;;
  P1d) for cmd in "${P1d[@]}"; do echo ">>> $cmd"; eval "$cmd"; done ;;
  P1)  for cmd in "${P1a[@]}" "${P1b[@]}" "${P1c[@]}" "${P1d[@]}"; do
         echo ">>> $cmd"; eval "$cmd"; done ;;
  P2)  for cmd in "${P2[@]}"; do echo ">>> $cmd"; eval "$cmd"; done ;;
  eval)
    for cmd in "${EVAL_ALL[@]}"; do
      echo ">>> $cmd"
      eval "$cmd" 2>/dev/null || echo "  (skip — no checkpoint yet)"
    done ;;
  *)
    echo "usage: bash run_diag_study.sh {print|P1a|P1b|P1c|P1d|P1|P2|eval}"
    exit 1 ;;
esac
