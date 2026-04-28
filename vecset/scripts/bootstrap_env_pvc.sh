#!/usr/bin/env bash
# Bootstrap the vedit_pvc conda environment on TACC Vista (or any cluster
# with Intel Data Center GPU Max / Ponte Vecchio nodes).
#
# Usage:
#   bash scripts/bootstrap_env_pvc.sh
#
# Prereq: the vedit_pvc env already exists with python 3.12, e.g.:
#   conda create -y -n vedit_pvc python=3.12
#
# After this script succeeds, run:
#   conda activate vedit_pvc
#   cd <hybrid-gen-pvc>/vecset && pip install -e .
#
# Env diffs vs vedit (the cuda env):
#   - torch is the +xpu build (PyTorch 2.8 from the official xpu wheel index)
#   - intel_extension_for_pytorch (IPEX) provides XPU device + ATen ops
#   - oneccl_bind_pt provides the 'ccl' distributed backend (replaces nccl)
#   - SKIPPED: flash-attn, pytorch3d, torch_scatter/sparse/cluster, spconv,
#     cupy, numba, llvmlite — none have XPU builds, none are imported by the
#     project source (verified). flash-attn is gated by VECSET_ATTN_BACKEND
#     and falls back to SDPA. pytorch3d.chamfer_distance has a torch.cdist
#     fallback in models/autoencoder.py. torch_cluster.fps will be replaced
#     by a pure-torch implementation in a follow-up code patch.

set -euo pipefail
ENV_NAME="vedit_pvc"
TORCH_VER="2.8.0"

eval "$(conda shell.bash hook)"
conda activate "${ENV_NAME}"

echo "=== Sanity: oneAPI runtime should be loaded for XPU runtime libs ==="
# On Vista, oneAPI libs come from `module load oneapi` at job-submit time.
# The IPEX wheel ships its own copy of the runtime, so this is informational.
module list 2>&1 | grep -i "oneapi" || echo "[INFO] no oneapi module currently loaded (ok for installs; needed at job runtime)"

echo "=== PyTorch ${TORCH_VER}+xpu ==="
# Official PyTorch xpu index ships torch/torchvision/torchaudio for Intel GPUs.
pip install torch=="${TORCH_VER}" torchvision torchaudio \
    --index-url https://download.pytorch.org/whl/xpu

echo "=== Intel Extension for PyTorch (IPEX, xpu build) ==="
# Pip resolves the +xpu wheel that matches the installed torch version.
pip install intel_extension_for_pytorch \
    --extra-index-url https://pytorch-extension.intel.com/release-whl/stable/xpu/us/

echo "=== oneCCL bindings for torch.distributed (backend='ccl') ==="
# Required for multi-GPU / multi-node training; replaces NCCL on XPU.
pip install oneccl_bind_pt \
    --extra-index-url https://pytorch-extension.intel.com/release-whl/stable/xpu/us/

echo "=== mcubes ==="
pip install PyMCubes==0.1.6

echo "=== Core scientific stack ==="
pip install \
    numpy==2.4.4 scipy==1.16.2 scikit-image==0.25.2 scikit-learn==1.7.2 \
    matplotlib pandas trimesh plyfile

echo "=== fpsample & point-cloud-utils ==="
# fpsample = CPU FPS (numpy/numba); usable as a CPU fallback for torch_cluster.fps.
# point-cloud-utils = mesh sampling / chamfer / hausdorff helpers used in eval.
pip install fpsample point-cloud-utils

echo "=== Mesh utilities ==="
pip install fast_simplification

echo "=== ML / training utilities ==="
pip install \
    einops timm omegaconf diffusers transformers \
    huggingface_hub safetensors datasets \
    tensorboard tensorboardX \
    tqdm loguru fire easydict addict \
    opencv-python Pillow imageio

echo "=== Misc ==="
pip install \
    gdown iopath portalocker ninja \
    PyYAML packaging click rich typer \
    psutil

echo ""
echo "=== DONE ==="
echo "Now run from the project root (hybrid-gen-pvc/vecset):"
echo "  conda activate ${ENV_NAME}"
echo "  pip install -e ."
echo ""
echo "Smoke test:"
echo "  python -c \"import torch, intel_extension_for_pytorch as ipex; \\"
echo "             print('xpu available:', torch.xpu.is_available(), \\"
echo "                   'devices:', torch.xpu.device_count())\""
echo ""
echo "Skipped vs cuda env (none are needed for this project):"
echo "  flash-attn        CUDA-only; SDPA fallback active when VECSET_ATTN_BACKEND!=flash_attn"
echo "  pytorch3d         project has torch.cdist Chamfer fallback"
echo "  torch_cluster.fps replaced by pure-torch FPS in follow-up patch"
echo "  torch_scatter/sparse, spconv, cupy, numba, llvmlite -- not imported by project"
