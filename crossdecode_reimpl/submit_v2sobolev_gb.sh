#!/bin/bash
#SBATCH -J v2sob_gb
#SBATCH -p gb
#SBATCH -A ASC26048
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH -t 12:00:00
#SBATCH -o /scratch/09030/shngt/3d_joint_rep/hybrid-gen/crossdecode_reimpl/output/sdf_sobolev_v2_1/slurm_%j.out
#SBATCH -e /scratch/09030/shngt/3d_joint_rep/hybrid-gen/crossdecode_reimpl/output/sdf_sobolev_v2_1/slurm_%j.err
# SDF + Sobolev (eikonal + normal-from-closest), standard VecSet recipe (blr 5e-5, clip 1).
# Single SDF decoder; point cloud read out at inference by Neural-Pull projection.
# 1 gb node = 4x GB200; batch 32 x accum 2 x 4 = eff 256. gb caps 12h -> AUTO-RESUME.
set -e
source /home1/09030/shngt/work/miniconda3/etc/profile.d/conda.sh
conda activate vedit
cd /scratch/09030/shngt/3d_joint_rep/hybrid-gen/crossdecode_reimpl

OUT=/scratch/09030/shngt/3d_joint_rep/hybrid-gen/crossdecode_reimpl/output/sdf_sobolev_v2_1
DATA=/scratch/09030/shngt/rotsync/shapenet_v2_sdf
mkdir -p $OUT

# compile check (fails fast on syntax error before burning a node)
python -m py_compile engines/engine_ae.py main_ae.py models/autoencoder.py

RESUME=""
LATEST=$(ls -1v $OUT/checkpoint-*.pth 2>/dev/null | tail -1 || true)
[ -n "${LATEST:-}" ] && RESUME="--resume $LATEST"
echo "$(date +%T) launching sobolev resume='${RESUME:-<fresh>}'"

export MASTER_PORT=29501
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

torchrun --standalone --nproc_per_node=4 \
    main_ae.py \
        --model point_vec1024x32_dim1024_depth24_nb \
        --mode sdf_sobolev \
        --data_path $DATA \
        --output_dir $OUT --log_dir $OUT \
        --num_workers 32 \
        --point_cloud_size 8192 \
        --batch_size 32 --accum_iter 2 \
        --epochs 1000 \
        --blr 5e-5 --warmup_epochs 5 --clip_grad 1 \
        --lambda_eikonal 0.1 --lambda_normal 1.0 \
        $RESUME
echo "$(date +%T) chunk done"
