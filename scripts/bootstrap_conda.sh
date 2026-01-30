#!/usr/bin/env bash
set -euo pipefail

# bootstrap_conda.sh
# Usage: ./scripts/bootstrap_conda.sh [env_name]
# Example (CPU):
#   ./scripts/bootstrap_conda.sh rerankers-msmarco
# Example (GPU):
#   TORCH_VARIANT=gpu FAISS_PACKAGE=faiss-gpu ./scripts/bootstrap_conda.sh rerankers-msmarco

ENV_NAME=${1:-rerankers-msmarco}
PYTHON_VERSION=${PYTHON_VERSION:-3.10}
TORCH_VARIANT=${TORCH_VARIANT:-cpu} # cpu | gpu
FAISS_PACKAGE=${FAISS_PACKAGE:-faiss-cpu}

if ! command -v conda >/dev/null 2>&1; then
  echo "conda is required but not found in PATH. Install Miniconda/Anaconda first." >&2
  exit 1
fi

if conda env list | awk '{print $1}' | grep -Fxq "$ENV_NAME"; then
  echo "Conda environment '$ENV_NAME' already exists. Skipping creation."
else
  echo "Creating conda environment '$ENV_NAME' with Python ${PYTHON_VERSION}..."
  conda create -y -n "$ENV_NAME" "python=${PYTHON_VERSION}"
fi

# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENV_NAME"

if [[ "$TORCH_VARIANT" == "gpu" ]]; then
  echo "Installing GPU PyTorch from the CUDA 12.1 index..."
  pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cu121
else
  echo "Installing CPU PyTorch..."
  pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
fi

echo "Installing benchmark dependencies (${FAISS_PACKAGE})..."
pip install --no-cache-dir datasets sentence-transformers pandas rank-bm25 tqdm "$FAISS_PACKAGE"

echo "Environment '$ENV_NAME' is ready. Activate it with:"
echo "  conda activate $ENV_NAME"
