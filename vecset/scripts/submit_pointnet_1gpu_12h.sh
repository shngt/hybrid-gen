#!/bin/bash
#SBATCH --job-name=pointnet_1gpu
#SBATCH --output=output/ae/pointnet_1gpu_%j.out
#SBATCH --error=output/ae/pointnet_1gpu_%j.err
#SBATCH --partition=gh
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=72
#SBATCH --time=12:00:00
#SBATCH --account=ASC25062
#SBATCH --mail-type=ALL
#SBATCH --mail-user=shashank.gupta@utexas.edu

# Single-GPU launcher for the PointNet+DeepSDF full-ShapeNet runs.
# Runs plain `python train.py` (no torchrun) so the config's batch_size/accum
# are used verbatim (eff_batch = 32 * 2 = 64, lr = 5e-4 * 64/256 = 1.25e-4).
# Data folder is set in the config, so nothing is hardcoded here.
set -eu

module purge
module load gcc/14.2.0 cuda/12.8 openmpi/5.0.5

source /home1/09030/shngt/work/miniconda3/etc/profile.d/conda.sh
conda activate vedit

cd /scratch/09030/shngt/3d_joint_rep/hybrid-gen/vecset

CONFIG=${1:?Usage: sbatch submit_pointnet_1gpu_12h.sh <config.yaml> [overrides...]}
echo "=== Job $SLURM_JOB_ID | $(hostname) | config: $CONFIG ==="
python train.py "$CONFIG" "${@:2}"
