#!/bin/bash
#SBATCH -p gpu
#SBATCH -A MCB26056
#SBATCH -N 1
#SBATCH --gres=gpu:4
#SBATCH -t 48:00:00
#SBATCH -o /scratch/09030/shngt/hybrid-gen/crossdecode_reimpl/output/%x_%j.out
# Horizon (GB200 x4) fresh Muon runs: MODE = sdf | joint_nvf, SEED = int.
# Submit from a LOGIN node with explicit --export values (zsh doesn't word-split loop vars):
#   sbatch -J muon_sdf_s0 --export=ALL,MODE=sdf,SEED=0 crossdecode_reimpl/submit_horizon_muon.slurm
# Measured on GB200 (2026-12-10): 2.45 min/epoch + 20 s val every 5 ep -> ~42 h for 1000 epochs,
# 103 GB/GPU peak. Checkpoint (3.4 G) every 5 epochs -> ~680 G per run.
# Optional PC_WEIGHT (joint_nvf pc-loss weight; main_ae default 1.0). At 1.0 the pc head never beats the
# zero-displacement baseline (val_loss_pc ~0.0031) -- seen in joint_nvf_v1 and the first Muon runs. When set,
# it is appended to the run name, e.g. joint_nvf_muon_pcw10_s0; unset keeps the original names.
# Optional OPTIM=adamw: same recipe with plain AdamW at blr 5e-5 (lr 5e-5 at eff batch 256, the old
# Vista setting; equals Muon's adamw_lr). Run name becomes e.g. sdf_adamw_s2. Unset/muon keeps the names.
# MODE=sdf_nvfq (matched-query control): SDF-only also trained on joint_nvf's NVF-band queries, with SDF
# labels from ${DATA}_nvfsdf (data_prep/gen_nvf_sdf.py). NVF_SDF_WEIGHT (default 1) weights that term and
# is appended to the name, e.g. sdf_nvfq_adamw_nvfw10_s0.
# Resumable: resubmitting the same MODE/SEED(/PC_WEIGHT) continues from the latest checkpoint and wandb run.
set -euo pipefail
: "${MODE:?set MODE=sdf|joint_nvf|sdf_nvfq}"; : "${SEED:?set SEED}"

case "$MODE" in
  sdf)       MODEL=point_vec1024x32_dim1024_depth24_nb ;;
  joint_nvf) MODEL=point_vec1024x32_dim1024_depth24_nb_joint_pc ;;
  sdf_nvfq)  MODEL=point_vec1024x32_dim1024_depth24_nb ;;   # matched-query control (SDF-only on joint_nvf's queries)
  *) echo "bad MODE=$MODE"; exit 1 ;;
esac

REPO=/scratch/09030/shngt/hybrid-gen
cd $REPO/crossdecode_reimpl
OPTIM=${OPTIM:-muon}
case "$OPTIM" in
  muon)  OPT_ARGS="--optimizer muon --muon_lr 1.5e-4 --adamw_lr 5e-5" ;;
  adamw) OPT_ARGS="--optimizer adamw --blr 5e-5" ;;
  *) echo "bad OPTIM=$OPTIM"; exit 1 ;;
esac
PCW_TAG=""; PCW_ARG=""
if [ -n "${PC_WEIGHT:-}" ]; then PCW_TAG="_pcw${PC_WEIGHT}"; PCW_ARG="--pc_weight $PC_WEIGHT"; fi
if [ -n "${NVF_SDF_WEIGHT:-}" ]; then PCW_TAG="${PCW_TAG}_nvfw${NVF_SDF_WEIGHT}"; PCW_ARG="$PCW_ARG --nvf_sdf_weight $NVF_SDF_WEIGHT"; fi
OUT=${OUT_ROOT:-$REPO/crossdecode_reimpl/output}/${MODE}_${OPTIM}${PCW_TAG}_s${SEED}   # dir name = wandb run name
DATA=$SCRATCH/rotsync/shapenet_v2_sdf                        # loader also reads ${DATA}_nvf
mkdir -p $OUT
RESUME=""; LATEST=$(ls -1v $OUT/checkpoint-*.pth 2>/dev/null | tail -1 || true)
[ -n "${LATEST:-}" ] && RESUME="--resume $LATEST"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "$(date) $(hostname) MODE=$MODE OPTIM=$OPTIM SEED=$SEED PC_WEIGHT=${PC_WEIGHT:-default} OUT=$OUT ${RESUME:-(fresh)}"
$REPO/.venv/bin/torchrun --standalone --nproc_per_node=4 \
    main_ae.py \
        --model $MODEL \
        --mode $MODE \
        --data_path $DATA \
        --output_dir $OUT --log_dir $OUT \
        --seed $SEED \
        --num_workers 32 \
        --point_cloud_size 8192 \
        --batch_size 32 --accum_iter 2 \
        --epochs 1000 --warmup_epochs 5 --clip_grad 1 \
        $OPT_ARGS \
        $PCW_ARG $RESUME
