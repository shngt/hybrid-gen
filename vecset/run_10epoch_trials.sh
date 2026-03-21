#!/bin/bash
# Sequence:
#   1. Wait for chairs_sdf (10 epochs, already running externally)
#   2. Run chairs_both for 10 epochs
#   3. Resume chairs_pc from checkpoint-50
#   4. Resume chairs_sdf from checkpoint-9  to epoch 20
#   5. Resume chairs_both from checkpoint-9 to epoch 20
set -e
PYTHON=~/miniconda3/envs/vecset/bin/python
cd /mnt/LIVELAB_NAS/shashank/3d_joint_rep/VecSetX/vecset

wait_for() {
    local config="$1"
    echo "[$(date '+%H:%M:%S')] Waiting for $config to finish..."
    while ps aux | grep -q "[t]rain.py $config"; do sleep 30; done
    echo "[$(date '+%H:%M:%S')] $config done."
}

# ── Step 1: wait for chairs_sdf (10 epochs, already launched) ────────────────
wait_for "configs/chairs_sdf.yaml"

# ── Step 2: chairs_both — 10 epochs ──────────────────────────────────────────
echo "[$(date '+%H:%M:%S')] Starting chairs_both (10 epochs)..."
"$PYTHON" train.py configs/chairs_both.yaml epochs=10 \
    dataset_folder=/mnt/LIVELAB_NAS/shashank/3d_joint_rep/data/shapenet_npz \
    2>&1 | tee output/ae/chairs_both/train.log
wait_for "configs/chairs_both.yaml"

# ── Step 3: resume chairs_pc from checkpoint-50 ───────────────────────────────
echo "[$(date '+%H:%M:%S')] Resuming chairs_pc from checkpoint-50..."
"$PYTHON" train.py configs/chairs_pc.yaml \
    dataset_folder=/mnt/LIVELAB_NAS/shashank/3d_joint_rep/data/shapenet_npz \
    resume=output/ae/chairs_pc/checkpoint-50.pth \
    2>&1 | tee -a output/ae/chairs_pc/train.log &
PC_PID=$!
echo "[$(date '+%H:%M:%S')] chairs_pc running in background (PID $PC_PID)."

# ── Step 4: resume chairs_sdf → epoch 20 ─────────────────────────────────────
echo "[$(date '+%H:%M:%S')] Resuming chairs_sdf to epoch 20..."
"$PYTHON" train.py configs/chairs_sdf.yaml epochs=20 \
    dataset_folder=/mnt/LIVELAB_NAS/shashank/3d_joint_rep/data/shapenet_npz \
    resume=output/ae/chairs_sdf/checkpoint-9.pth \
    2>&1 | tee -a output/ae/chairs_sdf/train.log
echo "[$(date '+%H:%M:%S')] chairs_sdf done (epoch 20)."

# ── Step 5: resume chairs_both → epoch 20 ────────────────────────────────────
echo "[$(date '+%H:%M:%S')] Resuming chairs_both to epoch 20..."
"$PYTHON" train.py configs/chairs_both.yaml epochs=20 \
    dataset_folder=/mnt/LIVELAB_NAS/shashank/3d_joint_rep/data/shapenet_npz \
    resume=output/ae/chairs_both/checkpoint-9.pth \
    2>&1 | tee -a output/ae/chairs_both/train.log
echo "[$(date '+%H:%M:%S')] chairs_both done (epoch 20)."

echo "[$(date '+%H:%M:%S')] All trials complete. chairs_pc (PID $PC_PID) continues in background."
