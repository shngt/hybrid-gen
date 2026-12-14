#!/bin/bash
# Multi-node VecSet training launcher for LS6 (A100, 3 GPUs/node).
#
#   sbatch -N 8 train_ls6.slurm                 # 8 nodes x 3 GPUs = 24 ranks
#   sbatch -N 2 -t 00:30:00 train_ls6.slurm     # 2-node smoke test
#   NAME=joint1 MODE=joint sbatch -N 8 train_ls6.slurm
#
# Every knob below is overridable from the environment at submit time.
# Vista's submit_train.py is NOT usable here: it hardcodes --nproc_per_node=1
# (GH200 = 1 GPU/node), sp53252's conda path, and the gh/ASC25062 queue+account.
#SBATCH -J vs_train
#SBATCH -p gpu-a100
#SBATCH -A CCR25018
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH -t 24:00:00
#SBATCH -o /scratch/09030/shngt/runs/%x_%j.out
#SBATCH -e /scratch/09030/shngt/runs/%x_%j.out
set -e

# ---- knobs -----------------------------------------------------------------
NAME=${NAME:-shp1_ls6}
MODE=${MODE:-sdf}                                       # sdf | pc | patch | joint
MODEL=${MODEL:-point_vec1024x32_dim1024_depth24_nb}
BS=${BS:-32}         # per-GPU, with CKPT=1: 26.4 GiB @ 32 on A100-40GB (headroom remains)
ACCUM=${ACCUM:-1}
EPOCHS=${EPOCHS:-1000}
BLR=${BLR:-5e-5}     # shp1's base lr; actual lr = BLR * eff_batch / 256
WARMUP=${WARMUP:-5}
BF16_COMM=${BF16_COMM:-1}   # DDP bf16 gradient compression (halves all-reduce traffic)
CKPT=${CKPT:-1}             # gradient-checkpoint the trunk: numerically identical, 4x the batch
NW=${NW:-16}         # per-rank dataloader workers (3 ranks/node x 16 = 48 of 128 cores)
DATA=${DATA:-/scratch/09030/shngt/shapenet_sph_pts_npz}
# ----------------------------------------------------------------------------

RUN=/scratch/09030/shngt/runs/$NAME
mkdir -p "$RUN"

source /work/09030/shngt/ls6/anaconda3/etc/profile.d/conda.sh
conda activate vset
cd /scratch/09030/shngt/hybrid-gen/crossdecode_reimpl

# Some LS6 nodes boot without the BeeGFS mount (seen on c302-004: /scratch is a
# local 150G stub and lmod dies on a missing lua-posix). Fail loudly, not 30s in.
for h in $(scontrol show hostnames "$SLURM_JOB_NODELIST"); do
  srun -N1 -n1 -w "$h" test -d "$DATA" \
    || { echo "FATAL: $DATA not visible on $h -- BeeGFS not mounted. Exclude it: sbatch -x $h ..."; exit 1; }
done

GPUS_PER_NODE=$(nvidia-smi -L | wc -l)
WORLD=$(( SLURM_NNODES * GPUS_PER_NODE ))
EFF=$(( BS * ACCUM * WORLD ))
LR=$(python -c "print(f'{$BLR * $EFF / 256:.3e}')")

export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)
export MASTER_PORT=$(( 29500 + SLURM_JOB_ID % 1000 ))   # avoid collisions between concurrent jobs
export OMP_NUM_THREADS=8
export PYTHONUNBUFFERED=1   # else a time-limited job loses its buffered iteration logs
export NCCL_DEBUG=WARN

echo "=================================================================="
echo " run          : $NAME   (mode=$MODE model=$MODEL)"
echo " nodes        : $SLURM_NNODES x $GPUS_PER_NODE GPU = $WORLD ranks"
echo " batch        : $BS/GPU x accum $ACCUM x $WORLD = eff $EFF   (shp1 used 224)"
echo " lr           : $LR  (blr $BLR)"
echo " rendezvous   : $MASTER_ADDR:$MASTER_PORT  (id $SLURM_JOB_ID)"
echo " output       : $RUN"
echo "=================================================================="

# One task per node; torchrun then forks one rank per GPU on that node.
# torchrun sets RANK/WORLD_SIZE/LOCAL_RANK, which init_distributed_mode checks
# BEFORE its SLURM_PROCID branch -- that ordering is what makes this work.
srun --ntasks=$SLURM_NNODES --ntasks-per-node=1 --cpu-bind=none \
  torchrun \
    --nproc_per_node=$GPUS_PER_NODE \
    --nnodes=$SLURM_NNODES \
    --rdzv_id=$SLURM_JOB_ID \
    --rdzv_backend=c10d \
    --rdzv_endpoint=$MASTER_ADDR:$MASTER_PORT \
  main_ae.py \
    --model $MODEL \
    --mode $MODE \
    --data_path $DATA \
    --output_dir $RUN --log_dir $RUN \
    --batch_size $BS --accum_iter $ACCUM \
    --blr $BLR --epochs $EPOCHS --warmup_epochs $WARMUP \
    --clip_grad 1.0 --weight_decay 0.05 --layer_decay 0.75 \
    --point_cloud_size 8192 --num_workers $NW \
    $( [ "$BF16_COMM" = 1 ] && echo --bf16_comm ) \
    $( [ "$CKPT" = 1 ] && echo --use_checkpoint ) \
    ${RESUME:+--resume $RESUME}
