#!/bin/bash
# Setup script - Python package installation for compute node.
# This runs inside the Apptainer container at build time.
set -e

export UV_SYSTEM_PYTHON=1
export UV_BREAK_SYSTEM_PACKAGES=1

# The base image already provides CUDA PyTorch. Keeping torch out of setup.sh
# avoids repeated large wheel downloads that exceeded the scheduler timeout.
python - <<'PY'
import torch
print(f"Using preinstalled torch {torch.__version__}")
PY

uv pip install --system \
    numpy==1.26.4 \
    scipy==1.11.4 \
    scikit-learn==1.3.2 \
    safetensors==0.4.5 \
    huggingface_hub==0.24.7 \
    sentencepiece==0.2.0 \
    filelock==3.13.1 \
    fsspec==2024.2.0 \
    jinja2==3.1.3 \
    networkx==3.2.1 \
    sympy==1.12 \
    typing_extensions==4.9.0

python - <<'PY'
import torch
import numpy
import scipy
import sklearn
import safetensors
import huggingface_hub
import sentencepiece

print("Verified AWM Python dependencies")
PY

echo "Setup complete - AWM dependencies installed"
