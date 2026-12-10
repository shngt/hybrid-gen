#!/bin/bash
#SBATCH -J v2muon
#SBATCH -p gb
#SBATCH -A ASC26034
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH -t 12:00:00
#SBATCH -o /scratch/09030/shngt/3d_joint_rep/hybrid-gen/crossdecode_reimpl/output/v2muon_%j.out
#SBATCH -e /scratch/09030/shngt/3d_joint_rep/hybrid-gen/crossdecode_reimpl/output/v2muon_%j.out
# joint_nvf trained with Muon (matrices) + AdamW (embeddings/norms/biases). TEMPLATE — on Horizon
# change -p/-A, the conda path, and --data_path. Muon lr 1.5e-4 / AdamW lr 5e-5 (warmup+cosine scheduled).
set -eu
source /home1/09030/shngt/work/miniconda3/etc/profile.d/conda.sh
conda activate vedit
cd /scratch/09030/shngt/3d_joint_rep/hybrid-gen/crossdecode_reimpl
OUT=/scratch/09030/shngt/3d_joint_rep/hybrid-gen/crossdecode_reimpl/output/joint_nvf_muon
DATA=/scratch/09030/shngt/rotsync/shapenet_v2_sdf
mkdir -p $OUT
RESUME=""; LATEST=$(ls -1v $OUT/checkpoint-*.pth 2>/dev/null | tail -1 || true)
[ -n "${LATEST:-}" ] && RESUME="--resume $LATEST"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MASTER_PORT=29500
torchrun --standalone --nproc_per_node=4 \
    main_ae.py \
        --model point_vec1024x32_dim1024_depth24_nb_joint_pc \
        --mode joint_nvf \
        --data_path $DATA \
        --output_dir $OUT --log_dir $OUT \
        --num_workers 32 \
        --point_cloud_size 8192 \
        --batch_size 32 --accum_iter 2 \
        --epochs 1000 --warmup_epochs 5 --clip_grad 1 \
        --optimizer muon --muon_lr 1.5e-4 --adamw_lr 5e-5 \
        $RESUME
