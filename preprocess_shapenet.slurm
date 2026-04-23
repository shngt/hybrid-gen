#!/bin/bash
#SBATCH -J preprocess_shapenet
#SBATCH -o preproc_sn_full_%j.out
#SBATCH -e preproc_sn_full_%j.err
#SBATCH -p gg
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 06:00:00             # Increased to 4 hours to prevent timeout
#SBATCH -A ASC25062

module load cuda/12.8
source ~/work/miniconda3/etc/profile.d/conda.sh
conda activate vedit

cd /scratch/09030/shngt/3d_joint_rep/hybrid-gen

# Defined categories in a clean variable with standard spaces to avoid parsing errors
CATEGORIES="02691156 02808440 02871439 02933112 02958343 03085013 03325088 03593526 \
03691459 03790512 03948459 04090263 04330267 04468005 02747177 02818832 02876657 \
02942699 02992529 03207941 03337140 03624134 03710193 03797390 03991062 04099429 \
04379243 04530566 02801938 02843684 02924116 02954340 03046257 03261776 03513137 \
03642806 03761084 03938244 04074963 04256520 04460130 02773838 02828884 02880940 \
02946921 03001627 03211117 03467517 03636649 03759954 03928116 04004475 04225987 \
04401088 04554684"

for CAT in $CATEGORIES; do
    echo "Processing category: $CAT"
    python preprocess_shapenet.py \
        --output_dir /scratch/09030/shngt/3d_joint_rep/data/shapenet_npz/ \
        --shapenet_root /scratch/09030/shngt/3d_joint_rep/data/ShapeNetCore \
        --num_workers 64 \
        --category $CAT
done
