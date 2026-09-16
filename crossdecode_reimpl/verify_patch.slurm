#!/bin/bash
#SBATCH -J verify_patch
#SBATCH -p gpu-a100-dev
#SBATCH -A CCR25018
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 00:20:00
#SBATCH -o /scratch/09030/shngt/hybrid-gen/crossdecode_reimpl/output/verify_%j.out
#SBATCH -e /scratch/09030/shngt/hybrid-gen/crossdecode_reimpl/output/verify_%j.out
set -e
source /work/09030/shngt/ls6/anaconda3/etc/profile.d/conda.sh
conda activate vset
cd /scratch/09030/shngt/hybrid-gen/crossdecode_reimpl
python verify_patch.py
echo "VERIFY DONE"
