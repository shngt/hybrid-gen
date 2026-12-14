#!/bin/bash
#SBATCH -p gb
#SBATCH -A ASC26034
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH -t 12:00:00
#SBATCH -o /scratch/09030/shngt/3d_joint_rep/hybrid-gen/crossdecode_reimpl/output/%x_%j.out
#SBATCH -e /scratch/09030/shngt/3d_joint_rep/hybrid-gen/crossdecode_reimpl/output/%x_%j.out
# Multi-seed replication of the no-tax result: sdf-only vs joint_nvf, latent32, shp1 recipe.
# Env knobs (pass via --export): SEED (int), MODE = sdf | joint.
#   sdf   -> OUT shp_v2_sdf_s<SEED>,  model ..._nb,          mode sdf
#   joint -> OUT joint_nvf_s<SEED>,   model ..._nb_joint_pc, mode joint_nvf
# eff batch 256 (32 x accum2 x 4 GPU), blr 5e-5. ~1.65 min/ep -> 1000 ep ~27.5h. 12h cap -> AUTO-RESUME.
set -eu
source /home1/09030/shngt/work/miniconda3/etc/profile.d/conda.sh
conda activate vedit
cd /scratch/09030/shngt/3d_joint_rep/hybrid-gen/crossdecode_reimpl
BASE=/scratch/09030/shngt/3d_joint_rep/hybrid-gen/crossdecode_reimpl/output
DATA=/scratch/09030/shngt/rotsync/shapenet_v2_sdf

: "${SEED:?set SEED}"; : "${MODE:?set MODE=sdf|joint}"
if [ "$MODE" = "sdf" ]; then
  OUT=$BASE/shp_v2_sdf_s${SEED}; MODEL=point_vec1024x32_dim1024_depth24_nb;          TMODE=sdf
elif [ "$MODE" = "joint" ]; then
  OUT=$BASE/joint_nvf_s${SEED};  MODEL=point_vec1024x32_dim1024_depth24_nb_joint_pc; TMODE=joint_nvf
else
  echo "bad MODE=$MODE"; exit 1
fi
mkdir -p $OUT

RESUME=""
LATEST=$(ls -1v $OUT/checkpoint-*.pth 2>/dev/null | tail -1 || true)
[ -n "${LATEST:-}" ] && RESUME="--resume $LATEST"
echo "$(date +%T) launching MODE=$MODE SEED=$SEED OUT=$OUT  resume='${RESUME:-<fresh>}'"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MASTER_PORT=29500

torchrun --standalone --nproc_per_node=4 \
    main_ae.py \
        --model $MODEL \
        --mode $TMODE \
        --data_path $DATA \
        --output_dir $OUT --log_dir $OUT \
        --num_workers 32 \
        --point_cloud_size 8192 \
        --batch_size 32 \
        --accum_iter 2 \
        --epochs 1000 \
        --blr 5e-5 \
        --warmup_epochs 5 \
        --clip_grad 1 \
        --seed $SEED \
        $RESUME
echo "$(date +%T) chunk done"
