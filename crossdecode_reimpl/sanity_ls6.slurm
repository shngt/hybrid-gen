#!/bin/bash
#SBATCH -J hg_sanity
#SBATCH -p gpu-a100-dev
#SBATCH -A CCR25018
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 01:00:00
#SBATCH -o /scratch/09030/shngt/hybrid-gen/crossdecode_reimpl/output/sanity_%j.out
#SBATCH -e /scratch/09030/shngt/hybrid-gen/crossdecode_reimpl/output/sanity_%j.out
set -e
source /work/09030/shngt/ls6/anaconda3/etc/profile.d/conda.sh
conda activate vset
cd /scratch/09030/shngt/hybrid-gen/crossdecode_reimpl
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -c "import torch; print('torch', torch.__version__, 'cuda avail', torch.cuda.is_available())"

echo "===== MIGRATION step 6 sanity: shp1 ep765 @ $(date +%H:%M:%S) ====="
python recon_gt_reimpl.py --model point_vec1024x32_dim1024_depth24_nb \
    --ckpt /scratch/09030/shngt/reimpl_ckpts/shp1/checkpoint-765.pth \
    --data /scratch/09030/shngt/shapenet_sph_pts_npz \
    --csv /scratch/09030/shngt/hybrid-gen/splits/shapenet_val_common_clean.csv \
    --resolution 128 --n_points 8192 \
    --out output/sanity_shp1_ls6.json
echo "DONE @ $(date +%H:%M:%S)"
