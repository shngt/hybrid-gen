#!/usr/bin/env bash
# Bootstrap the vedit conda environment on an x86_64 / amd64 cluster.
#
# Usage:
#   bash scripts/bootstrap_env_amd64.sh [CUDA_TAG]
#
# CUDA_TAG defaults to "cu126" (matches this cluster).
# Common alternatives: cu124, cu121, cu118.
# Check what CUDA the target cluster has with: nvcc --version
#
# After this script succeeds, run:
#   cd <project_root>/vecset && pip install -e .

set -euo pipefail
CUDA_TAG="${1:-cu126}"   # e.g. cu126, cu124
PY_VER="3.12"
ENV_NAME="vedit"
TORCH_VER="2.6.0"

echo "=== Creating conda env '${ENV_NAME}' (Python ${PY_VER}) ==="
conda create -y -n "${ENV_NAME}" python="${PY_VER}"
eval "$(conda shell.bash hook)"
conda activate "${ENV_NAME}"

echo "=== PyTorch ${TORCH_VER}+${CUDA_TAG} ==="
pip install torch=="${TORCH_VER}+${CUDA_TAG}" \
    torchvision torchaudio \
    --index-url "https://download.pytorch.org/whl/${CUDA_TAG}"

echo "=== PyTorch Geometric (scatter / cluster / sparse) ==="
# pyg.org hosts pre-built wheels keyed to exact torch+cuda version.
PYG_URL="https://data.pyg.org/whl/torch-${TORCH_VER}+${CUDA_TAG}.html"
pip install torch_scatter torch_sparse torch_cluster torch-geometric \
    --find-links "${PYG_URL}"

echo "=== FlashAttention 2 ==="
# flash-attn 2.8+ ships pre-built wheels for x86_64 + CUDA 12.x on PyPI.
# If pip can't find a matching wheel it will fall back to source build (slow).
pip install flash-attn==2.8.4 --no-build-isolation

echo "=== spconv ==="
# traveller59/spconv ships wheels named spconv-cu{118,121,122,124,126}.
# Adjust the package name to match your CUDA version.
SPCONV_PKG="spconv-${CUDA_TAG}"
pip install "${SPCONV_PKG}" || {
    echo "[WARN] No pre-built spconv wheel for ${CUDA_TAG}; building from source."
    echo "       This requires CUDA dev headers (nvcc) on PATH."
    pip install spconv --no-binary :all:
}

echo "=== pytorch3d ==="
# pytorch3d pre-built wheels: https://anaconda.org/pytorch3d/pytorch3d/files
# They often lag one PyTorch release. Try the official wheel first.
PT3D_URL="https://dl.fbaipublicfiles.com/pytorch3d/packaging/wheels/py312_${CUDA_TAG}_pyt260/pytorch3d-0.7.9-cp312-cp312-linux_x86_64.whl"
pip install "${PT3D_URL}" 2>/dev/null || {
    echo "[WARN] Pre-built pytorch3d wheel not found; building from source (requires nvcc)."
    pip install "git+https://github.com/facebookresearch/pytorch3d.git@v0.7.9" \
        --no-build-isolation
}

echo "=== CuPy ==="
# cupy-cuda12x covers all CUDA 12.x releases.
pip install cupy-cuda12x

echo "=== mcubes ==="
pip install PyMCubes==0.1.6

echo "=== Core scientific stack ==="
pip install \
    numpy==2.4.4 scipy==1.16.2 scikit-image==0.25.2 scikit-learn==1.7.2 \
    matplotlib pandas trimesh plyfile \
    numba llvmlite

echo "=== fpsample & point-cloud-utils ==="
# Both have x86_64 wheels on PyPI.
pip install fpsample point-cloud-utils

echo "=== Mesh utilities ==="
pip install pymeshlab fast_simplification psbody-mesh || {
    echo "[WARN] psbody-mesh may need: sudo apt install libboost-dev"
}

echo "=== ML / training utilities ==="
pip install \
    einops timm omegaconf diffusers transformers \
    huggingface_hub safetensors datasets \
    tensorboard tensorboardX \
    tqdm loguru fire easydict addict \
    optuna optuna-dashboard \
    opencv-python Pillow imageio \
    umap-learn pynndescent

echo "=== Misc ==="
pip install \
    gdown kaggle iopath portalocker \
    ccimport cumm pccm ninja \
    PyYAML packaging click rich typer \
    fastrlock psutil pyzmq

echo ""
echo "=== DONE ==="
echo "Now run from the project root (hybrid-gen/vecset):"
echo "  conda activate ${ENV_NAME}"
echo "  pip install -e ."
echo ""
echo "Packages that may still need manual attention:"
echo "  spconv  - if no wheel matched, built from source above"
echo "  pytorch3d - if no wheel matched, built from source above"
echo "  psbody-mesh - needs libboost-dev (apt/yum)"
