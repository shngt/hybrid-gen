#!/bin/bash
#SBATCH -J recon_gt
#SBATCH -p gh-dev
#SBATCH -A ASC25062
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 00:40:00
#SBATCH -o recon_gt_%j.out
#SBATCH -e recon_gt_%j.out
set -eu
source /home1/09030/shngt/work/miniconda3/etc/profile.d/conda.sh
conda activate vedit
cd /scratch/09030/shngt/3d_joint_rep/hybrid-gen/crossdecode_reimpl
mkdir -p output
CK=/scratch/09034/sp53252/hygen/vecset/output

echo "===== SDF recon-vs-GT: shp1 ep765 @ $(date +%H:%M:%S) ====="
python recon_gt_reimpl.py --model point_vec1024x32_dim1024_depth24_nb \
    --ckpt $CK/shp1/checkpoint-765.pth --resolution 128 --n_points 8192 \
    --out output/recon_gt_shp1.json

echo "===== JOINT recon-vs-GT: joint_nocon ep730 @ $(date +%H:%M:%S) ====="
python recon_gt_reimpl.py --model point_vec1024x32_dim1024_depth24_nb_joint \
    --ckpt $CK/joint_nocon/checkpoint-730.pth --resolution 128 --n_points 8192 \
    --out output/recon_gt_joint_nocon.json

echo "ALL DONE @ $(date +%H:%M:%S)"
