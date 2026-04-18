#!/bin/bash
# P0 eval gaps (E1-E4) from PUBLICATION_PLAN.md
#
# These are compute-cheap evals on runs that already finished training.
# Each block is independent; individual commands within a block are
# independent GPU jobs and can be launched in parallel (or with
# `parallel -j N`, `xargs -P N`, etc.) on a machine with enough VRAM.
#
# Per-command VRAM footprint: ~2-4 GB (batch=1 eval). A 24 GB GPU
# comfortably runs ~6 concurrent jobs; a 48 GB GPU ~12.
#
# Run from the vecset/ directory:
#   cd vecset && bash ../run_p0_evals.sh

set -euo pipefail

PY=${PY:-python}

# ─────────────────────────────────────────────────────────────────────────────
# E1 — Occ eval on Occ-only baseline (chairs_occ_only_dcgan)
# Output: output/ae/chairs_occ_only_dcgan/eval_occ_r64_val.json
# Note: no SDF/PC decoder → evaluate_mesh / eval_pc are N/A here.
#       If you want an "implicit-SDF-from-occ" mesh eval, that needs a new
#       script (marching cubes on the occ grid); tracked separately.
# ─────────────────────────────────────────────────────────────────────────────
E1=(
  "$PY eval/evaluate_occ.py configs/chairs_occ_only_dcgan.yaml resume=output/ae/chairs_occ_only_dcgan/checkpoint-999.pth"
)

# ─────────────────────────────────────────────────────────────────────────────
# E2 — Occ eval on 7 joint {SDF,PC,Occ} runs currently missing eval_occ_r64_val.json
# Output per run: output/ae/<cfg>/eval_occ_r64_val.json
# ─────────────────────────────────────────────────────────────────────────────
E2_CFGS=(
  chairs_both_dcgan_cons500_occcons500_wt0.1
  chairs_both_dcgan_cons500_occcons500_wt1.0
  chairs_both_dcgan_cons500_occmargin500_wt1.0
  chairs_both_dcgan_cons500_occmargindetach500_wt1.0
  chairs_both_dcgan_cons500_wt0.5_xonly
  chairs_both_dcgan_cons500_xonly
  chairs_both_dcgan_occcons100to500_then_cons500_wt1.0
)
E2=()
for c in "${E2_CFGS[@]}"; do
  E2+=("$PY eval/evaluate_occ.py configs/${c}.yaml resume=output/ae/${c}/checkpoint-999.pth")
done

# ─────────────────────────────────────────────────────────────────────────────
# E3 — Consistency eval (encode mode) on the 6 chairs headline SDF+PC+Occ runs
# Output per run: output/ae/<cfg>/eval_consistency_encode.json
# Flow-mode variant is optional; needs a flow checkpoint — see E4 mapping.
# ─────────────────────────────────────────────────────────────────────────────
E3_CFGS=(
  chairs_both_dcgan
  chairs_both_dcgan_cons500
  chairs_both_dcgan_cons500_wt0.5
  chairs_both_dcgan_cons500_occcons500_wt1.0
  chairs_both_dcgan_cons500_occmargin500_wt1.0
  chairs_both_dcgan_occcons100to500_then_cons500_wt1.0
)
E3=()
for c in "${E3_CFGS[@]}"; do
  E3+=("$PY eval/eval_consistency.py --ae_config configs/${c}.yaml --ae_ckpt output/ae/${c}/checkpoint-999.pth --source encode --resolution 128 --output_dir output/ae/${c}")
done

# ─────────────────────────────────────────────────────────────────────────────
# E4 — Generation eval on 8 completed flow runs with a clean AE mapping
# Output per run: output/flow/<name>/eval_gen_metrics.json
#
# Skipped (legacy flow runs with unclear/missing AE dir — investigate separately):
#   pc_1k, pointnet_both, pointnet_both_v{2,3,4,5}, pointnet_both_ep499,
#   pointnet_sdf, pointnet_sdf_ep499
# ─────────────────────────────────────────────────────────────────────────────
E4_NAMES=(
  chairs_both_dcgan
  chairs_both_dcgan_cons500_wt0.5
  chairs_both_dcgan_cons500_wt0.5_xonly
  chairs_both_film
  exp_both_nosurfel_1k
  exp_surfel_cons500_1k
  exp_surfel_consramp_1k
  pointnet_both_surfel_1k_fresh
)
E4=()
for n in "${E4_NAMES[@]}"; do
  E4+=("$PY eval/eval_generation.py --flow_ckpt output/flow/${n}/checkpoint-999.pth --ae_config configs/${n}.yaml --ae_ckpt output/ae/${n}/checkpoint-999.pth --n_samples 500 --n_steps 100 --resolution 128 --output_dir output/flow/${n}")
done

# ─────────────────────────────────────────────────────────────────────────────
# Dispatch
# ─────────────────────────────────────────────────────────────────────────────
ALL=("${E1[@]}" "${E2[@]}" "${E3[@]}" "${E4[@]}")

MODE=${1:-print}
case "$MODE" in
  print)
    printf '%s\n' "${ALL[@]}"
    ;;
  serial)
    for cmd in "${ALL[@]}"; do echo ">>> $cmd"; eval "$cmd"; done
    ;;
  parallel)
    # GNU parallel, concurrency from $J (default 4)
    J=${J:-4}
    printf '%s\n' "${ALL[@]}" | parallel -j "$J" --line-buffer
    ;;
  e1|e2|e3|e4)
    varname=${MODE^^}_NAMES
    arrname=${MODE^^}
    # shellcheck disable=SC1087
    eval "printf '%s\n' \"\${${arrname}[@]}\""
    ;;
  *)
    echo "usage: bash run_p0_evals.sh {print|serial|parallel|e1|e2|e3|e4}"
    exit 1
    ;;
esac
