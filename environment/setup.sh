#!/bin/bash
# Setup script - Python package installation for compute node.
# This runs inside the Apptainer container at build time.
set -e

export UV_SYSTEM_PYTHON=1
export UV_BREAK_SYSTEM_PACKAGES=1

# Install Python packages needed for AWM fingerprinting
# Install torch with CUDA support (GPU version for compute nodes)
# Using uv for faster installation (pre-installed in container)
uv pip install --system \
    torch \
    --index-url https://download.pytorch.org/whl/cu121

uv pip install --system \
    numpy scipy scikit-learn safetensors huggingface_hub sentencepiece

echo "Setup complete - AWM dependencies installed"
