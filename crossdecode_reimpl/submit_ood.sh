#!/bin/bash
#SBATCH -J ood_eval
#SBATCH -p gh-dev
#SBATCH -A ASC25062
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 00:50:00
#SBATCH -o ood_eval_%j.out
#SBATCH -e ood_eval_%j.out
set -eu
source /home1/09030/shngt/work/miniconda3/etc/profile.d/conda.sh
conda activate vedit
cd /scratch/09030/shngt/3d_joint_rep/hybrid-gen/crossdecode_reimpl
mkdir -p output
CK=/scratch/09034/sp53252/hygen/vecset/output
OOD=/scratch/09030/shngt/3d_joint_rep/data/objaverse_ood_npz
CSV=$OOD/objaverse_ood.csv

echo "############ OOD = Objaverse (60 shapes: animals/food/misc) ############"

echo "===== [1/4] OOD recon-vs-GT: SDF-only shp1 ep765 @ $(date +%H:%M:%S) ====="
python recon_gt_reimpl.py --model point_vec1024x32_dim1024_depth24_nb \
    --ckpt $CK/shp1/checkpoint-765.pth --data $OOD --csv $CSV \
    --resolution 128 --n_points 8192 --out output/ood_recon_shp1.json

echo "===== [2/4] OOD recon-vs-GT: JOINT joint_nocon ep730 @ $(date +%H:%M:%S) ====="
python recon_gt_reimpl.py --model point_vec1024x32_dim1024_depth24_nb_joint \
    --ckpt $CK/joint_nocon/checkpoint-730.pth --data $OOD --csv $CSV \
    --resolution 128 --n_points 8192 --out output/ood_recon_joint_nocon.json

echo "===== [3/4] OOD consistency SEPARATE (shp1 + patch1 ep235) @ $(date +%H:%M:%S) ====="
python consistency_reimpl.py --mode separate \
    --sdf_ckpt $CK/shp1/checkpoint-765.pth \
    --patch_ckpt $CK/patch1/checkpoint-235.pth \
    --data $OOD --csv $CSV --out output/ood_consistency_separate.json

echo "===== [4/4] OOD consistency JOINT (joint_nocon ep730) @ $(date +%H:%M:%S) ====="
python consistency_reimpl.py --mode joint \
    --joint_ckpt $CK/joint_nocon/checkpoint-730.pth \
    --data $OOD --csv $CSV --out output/ood_consistency_joint.json

echo "ALL OOD DONE @ $(date +%H:%M:%S)"
