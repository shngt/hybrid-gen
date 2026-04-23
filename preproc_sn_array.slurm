#!/bin/bash
#SBATCH -J preproc_sn_array
#SBATCH -o logs/preproc_%A_%a.out   # %A is array job ID, %a is the array task index
#SBATCH -e logs/preproc_%A_%a.err
#SBATCH -p gg
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 02:00:00                 # Only takes the time of 1 category!
#SBATCH -A ASC25062
#SBATCH --array=30-54%15             # Runs indices 0 to 54. Max 15 nodes at a time.

module load cuda/12.8
source ~/work/miniconda3/etc/profile.d/conda.sh
conda activate vedit

cd /scratch/09030/shngt/3d_joint_rep/hybrid-gen

# Fix the C++ multi-threading crash (BrokenProcessPool error)
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

# Define your categories as a bash array (Notice the parentheses instead of quotes)
CATEGORIES=(02691156 02808440 02871439 02933112 02958343 03085013 03325088 03593526 \
03691459 03790512 03948459 04090263 04330267 04468005 02747177 02818832 02876657 \
02942699 02992529 03207941 03337140 03624134 03710193 03797390 03991062 04099429 \
04379243 04530566 02801938 02843684 02924116 02954340 03046257 03261776 03513137 \
03642806 03761084 03938244 04074963 04256520 04460130 02773838 02828884 02880940 \
02946921 03001627 03211117 03467517 03636649 03759954 03928116 04004475 04225987 \
04401088 04554684)

# SLURM_ARRAY_TASK_ID goes from 0 to 54. Use it to pick ONE category for this specific node.
TARGET_CATEGORY=${CATEGORIES[$SLURM_ARRAY_TASK_ID]}

echo "Running on node: $(hostname)"
echo "Processing Category: $TARGET_CATEGORY"

# Create a logs directory if it doesn't exist so %A_%a outputs don't fail
mkdir -p logs

python preprocess_shapenet.py \
    --output_dir /scratch/09030/shngt/3d_joint_rep/data/shapenet_npz/ \
    --shapenet_root /scratch/09030/shngt/3d_joint_rep/data/ShapeNetCore \
    --num_workers 32 \
    --category $TARGET_CATEGORY