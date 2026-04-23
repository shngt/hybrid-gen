#!/bin/bash
#SBATCH --job-name=vecset_full
#SBATCH --output=output/ae/vecset_full_%j.out
#SBATCH --error=output/ae/vecset_full_%j.err
#SBATCH --partition=gh
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --time=01:00:00
#SBATCH --account=ASC25062
#SBATCH --mail-type=ALL
#SBATCH --mail-user=shashank.gupta@utexas.edu

set -eu

module purge
module load gcc/14.2.0 cuda/12.8 openmpi/5.0.5

source /home1/09030/shngt/work/miniconda3/etc/profile.d/conda.sh
conda activate vedit

CONFIG=${1:?Usage: sbatch submit_vecset_full.sh <config.yaml>}
echo "=== Training with config: $CONFIG ==="
python train.py "$CONFIG" data.folder=/scratch/09030/shngt/3d_joint_rep/data/shapenet_npz
