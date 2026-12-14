#!/bin/bash
#SBATCH --job-name=eval_cmp
#SBATCH --output=output/ae/eval_cmp_%j.out
#SBATCH --error=output/ae/eval_cmp_%j.err
#SBATCH --partition=gh
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=72
#SBATCH --time=08:00:00
#SBATCH --account=ASC25062

# PointNet vs VecSet reconstruction comparison on the common-clean split
# (held out from BOTH training sets). One harness -> identical chamfer_l2sq +
# marching-cubes metric for both families. SDF at MC 128^3.
set -eu
module purge
module load gcc/14.2.0 cuda/12.8 openmpi/5.0.5
source /home1/09030/shngt/work/miniconda3/etc/profile.d/conda.sh
conda activate vedit
cd /scratch/09030/shngt/3d_joint_rep/hybrid-gen/vecset

CSV=/scratch/09030/shngt/3d_joint_rep/data/shapenet_npz_spher/shapenet_val_common_clean.csv
RES=128

run() {  # <config> <ckpt-epoch>
  cfg=$1; ep=$2
  echo "========================= EVAL $cfg (ep$ep) ========================="
  python eval/evaluate.py "configs/$cfg.yaml" \
      "resume=output/ae/$cfg/checkpoint-$ep.pth" \
      --val-csv "$CSV" --mesh-resolution $RES --n-points 8192
}

run pointnet_full_sdf_spher   149
run pointnet_full_pc_spher    149
run pointnet_full_both_spher  149
run vecset_full_sdf_reimpl1k  200
run vecset_full_pc_reimpl1k   200
run vecset_full_both_reimpl1k 200
echo "ALL EVALS DONE"
