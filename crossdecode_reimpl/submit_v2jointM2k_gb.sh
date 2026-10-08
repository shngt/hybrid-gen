#!/bin/bash
#SBATCH -J v2jointM2k_gb
#SBATCH -p gb
#SBATCH -A ASC26034
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH -t 12:00:00
#SBATCH -o /scratch/09030/shngt/3d_joint_rep/hybrid-gen/crossdecode_reimpl/output/joint_pc_nvf_M2048_v1/slurm_%j.out
#SBATCH -e /scratch/09030/shngt/3d_joint_rep/hybrid-gen/crossdecode_reimpl/output/joint_pc_nvf_M2048_v1/slurm_%j.err
# SDF-only VecSet on shapenet_v2_sdf (new data, seeded-shuffle split), shp1 recipe.
# 1 gb node = 4x GB200(189G); batch 32 x accum 2 x 4 GPU = effective 256 (blr 5e-5 -> lr 5e-5).
#   (batch 64 runs but peaks 180/189G single-GPU -> no DDP headroom; 32 peaks ~93G.)
# REQUIRES a Blackwell-capable env: torch>=2.7/cu12.8+ (here 2.13/cu132, arch sm_100) AND
#   torch_cluster rebuilt WITH cuda: FORCE_CUDA=1 TORCH_CUDA_ARCH_LIST="9.0;10.0" nvcc>=13
#   pip install torch_cluster --force-reinstall --no-build-isolation --no-deps
#   (a plain reinstall builds CPU-only -> "Not compiled with CUDA support" at fps).
# Measured: ~0.27 s/step, ~1.65 min/epoch -> 1000 ep ~27.5h. gb caps 12h/job -> AUTO-RESUME.
set -eu
source /home1/09030/shngt/work/miniconda3/etc/profile.d/conda.sh
conda activate vedit
cd /scratch/09030/shngt/3d_joint_rep/hybrid-gen/crossdecode_reimpl

OUT=/scratch/09030/shngt/3d_joint_rep/hybrid-gen/crossdecode_reimpl/output/joint_pc_nvf_M2048_v1
DATA=/scratch/09030/shngt/rotsync/shapenet_v2_sdf
mkdir -p $OUT

# auto-resume: newest checkpoint-*.pth if any
RESUME=""
LATEST=$(ls -1v $OUT/checkpoint-*.pth 2>/dev/null | tail -1 || true)
[ -n "${LATEST:-}" ] && RESUME="--resume $LATEST"
echo "$(date +%T) launching  resume='${RESUME:-<fresh>}'"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MASTER_PORT=29500

torchrun --standalone --nproc_per_node=4 \
    main_ae.py \
        --model point_vec2048x32_dim1024_depth24_nb_joint_pc \
        --mode joint_pc \
        --data_path $DATA \
        --output_dir $OUT --log_dir $OUT \
        --num_workers 32 \
        --point_cloud_size 8192 \
        --batch_size 16 \
        --accum_iter 4 \
        --epochs 1000 \
        --blr 5e-5 \
        --warmup_epochs 5 \
        --clip_grad 1 \
        --pc_near_only \
        $RESUME
echo "$(date +%T) chunk done"
