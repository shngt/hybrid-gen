#!/bin/bash
# Monitor preprocessing and launch three ablation experiments sequentially.
# Usage: bash launch_experiments.sh [--dry-run]
#
# Waits until shapenet_train.csv and shapenet_val.csv appear, then runs:
#   1. chairs_sdf   (SDF only)
#   2. chairs_pc    (Chamfer only)
#   3. chairs_both  (joint)
# Each experiment runs to completion before the next starts.

set -e

VECSET_DIR="$(cd "$(dirname "$0")/vecset" && pwd)"
DATA_DIR="/mnt/LIVELAB_NAS/shashank/3d_joint_rep/data/shapenet_npz"
PYTHON=~/miniconda3/envs/vecset/bin/python
TRAIN_CSV="$DATA_DIR/shapenet_train.csv"
VAL_CSV="$DATA_DIR/shapenet_val.csv"
DRY_RUN=0
[[ "${1:-}" == "--dry-run" ]] && DRY_RUN=1

echo "=== VecSetX ablation launcher ==="
echo "Waiting for preprocessing to finish..."
echo "  Watching: $TRAIN_CSV"

# Poll until both CSV files exist
while [[ ! -f "$TRAIN_CSV" || ! -f "$VAL_CSV" ]]; do
    n=$(ls "$DATA_DIR/03001627/"*.npz 2>/dev/null | wc -l)
    echo "  $(date '+%H:%M:%S')  preprocessed: $n / ~6778 models"
    sleep 60
done

echo "Preprocessing complete. CSV files found."
echo "  Train: $(wc -l < "$TRAIN_CSV") rows"
echo "  Val:   $(wc -l < "$VAL_CSV") rows"

run_exp() {
    local name="$1"
    local config="$2"
    echo ""
    echo "========================================"
    echo "  Experiment: $name"
    echo "  Config:     $config"
    echo "  Started:    $(date)"
    echo "========================================"
    if [[ $DRY_RUN -eq 1 ]]; then
        echo "[DRY RUN] would run: $PYTHON train.py $config"
    else
        cd "$VECSET_DIR"
        "$PYTHON" train.py "$config" 2>&1 | tee "$VECSET_DIR/output/ae/$name/train.log"
    fi
    echo "  Finished:   $(date)"
}

mkdir -p "$VECSET_DIR/output/ae/chairs_sdf"
mkdir -p "$VECSET_DIR/output/ae/chairs_pc"
mkdir -p "$VECSET_DIR/output/ae/chairs_both"

run_exp "chairs_sdf"  "configs/chairs_sdf.yaml"
run_exp "chairs_pc"   "configs/chairs_pc.yaml"
run_exp "chairs_both" "configs/chairs_both.yaml"

echo ""
echo "All experiments complete."
echo "View results: tensorboard --logdir $VECSET_DIR/output/ae/"
