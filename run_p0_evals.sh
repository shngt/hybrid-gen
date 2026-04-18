#!/bin/bash
# Refined paper evaluation plan — 7-cell chairs ablation for the
# orthogonal-decoder study. Run from the vecset/ directory.
#
# CELL MAP
#   #1  {SDF}           exp_sdf_only_1k
#   #2  {PC}            exp_pc_only_1k
#   #3  {Occ}           chairs_occ_only_dcgan
#   #4  {SDF,PC}        no cons, surfel input          pointnet_both_surfel_1k_fresh
#   #5  {SDF,PC}        +cons bidir λ=0.5  (ep 500)    exp_surfel_cons500_wt0.5_1k    ← NEEDS TRAINING (Block D)
#   #5b {SDF,PC}        +cons bidir λ=1.0  (ep 500)    exp_surfel_cons500_1k          ← λ-sensitivity
#   #6  {SDF,PC,Occ}    no cons                         chairs_both_dcgan
#   #7  {SDF,PC,Occ}    +cons bidir λ=0.5  (ep 500)    chairs_both_dcgan_cons500_wt0.5_xonly
#   #8  {PC,Occ}        no cons                         pointnet_pc_occ_surfel         ← NEEDS TRAINING (Block E)
#   #9  {SDF,Occ}       no cons                         pointnet_sdf_occ_surfel        ← NEEDS TRAINING (Block E)
#
# Usage:
#   cd vecset
#   bash ../run_p0_evals.sh print          # dump commands
#   bash ../run_p0_evals.sh serial         # run sequentially
#   J=6 bash ../run_p0_evals.sh parallel   # GNU parallel, concurrency J
#   bash ../run_p0_evals.sh {A|B|C}        # run a single block

set -euo pipefail

PY=${PY:-python}

# ─────────────────────────────────────────────────────────────────────────────
# BLOCK A — AE evaluation gaps (quick; no training)
#   A1. Unified eval on cell #3 (occ only)         → writes eval_occ_r64_val.json
#   A2. Unified eval on cell #7 (needs occ, --only)
#       mesh+pc already exist; run only the occ branch to avoid re-doing MC.
#   A3. Consistency-encode eval on cell #7
# ─────────────────────────────────────────────────────────────────────────────
A=(
  "$PY eval/evaluate.py configs/chairs_occ_only_dcgan.yaml resume=output/ae/chairs_occ_only_dcgan/checkpoint-999.pth"
  "$PY eval/evaluate.py configs/chairs_both_dcgan_cons500_wt0.5_xonly.yaml resume=output/ae/chairs_both_dcgan_cons500_wt0.5_xonly/checkpoint-999.pth --only occ"
  "$PY eval/eval_consistency.py --ae_config configs/chairs_both_dcgan_cons500_wt0.5_xonly.yaml --ae_ckpt output/ae/chairs_both_dcgan_cons500_wt0.5_xonly/checkpoint-999.pth --source encode --resolution 128 --output_dir output/ae/chairs_both_dcgan_cons500_wt0.5_xonly"
)

# ─────────────────────────────────────────────────────────────────────────────
# BLOCK B — Generation eval on already-trained flows (cells 4, 5, 6, 7)
# Each runs sample_flow + pairwise CD to get COV / MMD / 1-NNA.
# ─────────────────────────────────────────────────────────────────────────────
B_NAMES=(
  pointnet_both_surfel_1k_fresh            # cell #4
  exp_surfel_cons500_1k                    # cell #5b (λ=1.0 variant, flow already trained)
  chairs_both_dcgan                        # cell #6
  chairs_both_dcgan_cons500_wt0.5_xonly    # cell #7
)
B=()
for n in "${B_NAMES[@]}"; do
  B+=("$PY eval/eval_generation.py --flow_ckpt output/flow/${n}/checkpoint-999.pth --ae_config configs/${n}.yaml --ae_ckpt output/ae/${n}/checkpoint-999.pth --n_samples 500 --n_steps 100 --resolution 128 --output_dir output/flow/${n}")
done

# ─────────────────────────────────────────────────────────────────────────────
# BLOCK C — Train rectified flow on SDF-only latents, then gen eval (cell #1)
# Latents already cached at output/latents/exp_sdf_only_1k/.
# Flow config: configs/flow_exp_sdf_only_1k.yaml (points at those latents).
# Flow training is ~1-2 GPU-hours on a single GPU.
# ─────────────────────────────────────────────────────────────────────────────
C=(
  "$PY train_flow.py configs/flow_exp_sdf_only_1k.yaml"
  "$PY eval/eval_generation.py --flow_ckpt output/flow/exp_sdf_only_1k/checkpoint-999.pth --ae_config configs/exp_sdf_only_1k.yaml --ae_ckpt output/ae/exp_sdf_only_1k/checkpoint-999.pth --n_samples 500 --n_steps 100 --resolution 128 --output_dir output/flow/exp_sdf_only_1k"
)

# ─────────────────────────────────────────────────────────────────────────────
# BLOCK D — SDF+PC at λ=0.5 for direct comparison with triplet cell #7
# New AE training (warm-starts from cell #5b at ep 500 → ~500 new epochs),
# then latent cache, flow training, and generation eval.
#   AE training        ~12 GPU-hours (half of a fresh 1000-ep run).
#   Flow training      ~1-2 GPU-hours.
#   Gen eval           ~30 min.
# These run sequentially — each step depends on the previous.
# ─────────────────────────────────────────────────────────────────────────────
D=(
  "$PY train.py configs/exp_surfel_cons500_wt0.5_1k.yaml"
  "$PY cache_latents.py configs/exp_surfel_cons500_wt0.5_1k.yaml --checkpoint output/ae/exp_surfel_cons500_wt0.5_1k/checkpoint-999.pth --output_dir output/latents/exp_surfel_cons500_wt0.5_1k"
  "$PY train_flow.py configs/flow_exp_surfel_cons500_wt0.5_1k.yaml"
  "$PY eval/eval_generation.py --flow_ckpt output/flow/exp_surfel_cons500_wt0.5_1k/checkpoint-999.pth --ae_config configs/exp_surfel_cons500_wt0.5_1k.yaml --ae_ckpt output/ae/exp_surfel_cons500_wt0.5_1k/checkpoint-999.pth --n_samples 500 --n_steps 100 --resolution 128 --output_dir output/flow/exp_surfel_cons500_wt0.5_1k"
)

# ─────────────────────────────────────────────────────────────────────────────
# BLOCK E — Remaining pair ablations: {SDF,Occ} and {PC,Occ}, no consistency
# Both cells need fresh AE training from scratch (no warm-start twin exists),
# then per-representation eval, latent cache, flow, and gen eval.
# Cell #9 {SDF,Occ} gen eval works with existing eval_generation.py (SDF path).
# Cell #8 {PC,Occ} gen eval is BLOCKED on the PC/Occ-decoder eval path —
# listed below but needs code extension before the gen line runs.
#
# Each AE is a fresh 1000-ep run (~1 GPU-day), same optimizer/batch/recipe
# as chairs_both_dcgan, so apples-to-apples with cells 6 and 7.
# The two pairs are INDEPENDENT — can launch in parallel.
# Within each pair the four steps are SEQUENTIAL.
# ─────────────────────────────────────────────────────────────────────────────
E_SDF_OCC=(
  "$PY train.py configs/pointnet_sdf_occ_surfel.yaml"
  "$PY eval/evaluate.py configs/pointnet_sdf_occ_surfel.yaml resume=output/ae/pointnet_sdf_occ_surfel/checkpoint-999.pth"
  "$PY cache_latents.py configs/pointnet_sdf_occ_surfel.yaml --checkpoint output/ae/pointnet_sdf_occ_surfel/checkpoint-999.pth --output_dir output/latents/pointnet_sdf_occ_surfel"
  "$PY train_flow.py configs/flow_pointnet_sdf_occ_surfel.yaml"
  "$PY eval/eval_generation.py --flow_ckpt output/flow/pointnet_sdf_occ_surfel/checkpoint-999.pth --ae_config configs/pointnet_sdf_occ_surfel.yaml --ae_ckpt output/ae/pointnet_sdf_occ_surfel/checkpoint-999.pth --n_samples 500 --n_steps 100 --resolution 128 --output_dir output/flow/pointnet_sdf_occ_surfel"
)

E_PC_OCC=(
  "$PY train.py configs/pointnet_pc_occ_surfel.yaml"
  "$PY eval/evaluate.py configs/pointnet_pc_occ_surfel.yaml resume=output/ae/pointnet_pc_occ_surfel/checkpoint-999.pth"
  "$PY cache_latents.py configs/pointnet_pc_occ_surfel.yaml --checkpoint output/ae/pointnet_pc_occ_surfel/checkpoint-999.pth --output_dir output/latents/pointnet_pc_occ_surfel"
  "$PY train_flow.py configs/flow_pointnet_pc_occ_surfel.yaml"
  # Gen eval for cell #8 is BLOCKED — eval_generation.py uses the SDF → MC path,
  # and {PC,Occ} has no trained SDF decoder. Deferred with cells #2 and #3 until
  # a PC-decoder or Occ-decoder gen-eval variant is written.
  # "$PY eval/eval_generation.py --flow_ckpt output/flow/pointnet_pc_occ_surfel/checkpoint-999.pth --ae_config configs/pointnet_pc_occ_surfel.yaml --ae_ckpt output/ae/pointnet_pc_occ_surfel/checkpoint-999.pth ..."
)

E=("${E_SDF_OCC[@]}" "${E_PC_OCC[@]}")

# ─────────────────────────────────────────────────────────────────────────────
# NOT INCLUDED (needs code extension — flag before launching):
#   Cell #2 {PC}  gen eval: eval_generation.py expects an SDF decoder
#     (decode_sdf → marching cubes). Needs a PC-decoder variant
#     (latent → PC decoder → points, skip MC). Then:
#       - new flow config flow_exp_pc_only_1k.yaml (like the SDF version)
#       - train flow
#       - eval_generation_pc.py (new file)
#
#   Cell #3 {Occ} gen eval: same story, Occ path:
#     decode_occ → marching cubes on occ grid (at value 0.5) → points.
#     Needs a latent cache first (cache_latents.py on chairs_occ_only_dcgan),
#     plus a new flow config and an Occ-decoder eval_generation variant.
#
#   Cell #8 {PC,Occ} gen eval: shares the same blocker as cells #2 / #3.
#     Once the PC-decoder or Occ-decoder gen-eval variant exists, re-enable
#     the commented-out final line in E_PC_OCC above.
# ─────────────────────────────────────────────────────────────────────────────

ALL=("${A[@]}" "${B[@]}" "${C[@]}" "${D[@]}" "${E[@]}")

MODE=${1:-print}
case "$MODE" in
  print)   printf '%s\n' "${ALL[@]}" ;;
  serial)  for cmd in "${ALL[@]}"; do echo ">>> $cmd"; eval "$cmd"; done ;;
  parallel)
    J=${J:-4}
    printf '%s\n' "${ALL[@]}" | parallel -j "$J" --line-buffer
    ;;
  A) printf '%s\n' "${A[@]}" ;;
  B) printf '%s\n' "${B[@]}" ;;
  C) printf '%s\n' "${C[@]}" ;;
  D) printf '%s\n' "${D[@]}" ;;
  E) printf '%s\n' "${E[@]}" ;;
  E_sdf_occ) printf '%s\n' "${E_SDF_OCC[@]}" ;;
  E_pc_occ)  printf '%s\n' "${E_PC_OCC[@]}" ;;
  *)
    echo "usage: bash run_p0_evals.sh {print|serial|parallel|A|B|C|D|E|E_sdf_occ|E_pc_occ}"
    exit 1
    ;;
esac
