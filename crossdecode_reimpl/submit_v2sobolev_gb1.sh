#!/bin/bash
#SBATCH -J v2sob_gb1
#SBATCH -p gb
#SBATCH -A ASC26048
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH -t 12:00:00
#SBATCH -o /scratch/09030/shngt/3d_joint_rep/hybrid-gen/crossdecode_reimpl/output/sdf_sobolev_v2_1/slurm_%j.out
#SBATCH -e /scratch/09030/shngt/3d_joint_rep/hybrid-gen/crossdecode_reimpl/output/sdf_sobolev_v2_1/slurm_%j.out
# SINGLE-GPU sdf_sobolev. DDP cannot do create_graph=True double-backward; single-GPU
# (no DDP wrap) is the verified-working path. 1 GH200, batch 16 x accum 16 = eff 256.
# Run python directly (NOT srun/torchrun) + unset dist env -> "Not using distributed mode".
set -e
source /home1/09030/shngt/work/miniconda3/etc/profile.d/conda.sh
conda activate vedit
cd /scratch/09030/shngt/3d_joint_rep/hybrid-gen/crossdecode_reimpl
OUT=/scratch/09030/shngt/3d_joint_rep/hybrid-gen/crossdecode_reimpl/output/sdf_sobolev_v2_1
DATA=/scratch/09030/shngt/rotsync/shapenet_v2_sdf
mkdir -p $OUT
python -m py_compile engines/engine_ae.py main_ae.py
unset RANK WORLD_SIZE LOCAL_RANK MASTER_ADDR MASTER_PORT SLURM_PROCID OMPI_COMM_WORLD_RANK OMPI_COMM_WORLD_SIZE OMPI_COMM_WORLD_LOCAL_RANK
export PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0
RESUME=""; LATEST=$(ls -1v $OUT/checkpoint-*.pth 2>/dev/null | tail -1 || true); [ -n "${LATEST:-}" ] && RESUME="--resume $LATEST"
echo "$(date +%T) sobolev single-GPU resume='${RESUME:-<fresh>}'"
python main_ae.py \
    --model point_vec1024x32_dim1024_depth24_nb --mode sdf_sobolev \
    --data_path $DATA --output_dir $OUT --log_dir $OUT \
    --num_workers 16 --point_cloud_size 8192 \
    --batch_size 16 --accum_iter 16 \
    --epochs 1000 --blr 5e-5 --warmup_epochs 5 --clip_grad 1 \
    --lambda_eikonal 0.1 --lambda_normal 1.0 --sobolev_start_epoch 100 $RESUME
echo "$(date +%T) chunk done"
