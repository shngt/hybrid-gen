#!/bin/bash
#SBATCH -J vis_story
#SBATCH -p gpu
#SBATCH -A MCB26056
#SBATCH -N 1
#SBATCH --gres=gpu:1
#SBATCH -t 00:30:00
#SBATCH -o logs/%x_%j.out
# Qualitative PNGs for notes/figures/ (crossdecode_reimpl/visual_decode_story.py).  sbatch crossdecode_reimpl/visual_decode_story.slurm  # from repo root
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}/crossdecode_reimpl"
../.venv/bin/python -W ignore visual_decode_story.py
