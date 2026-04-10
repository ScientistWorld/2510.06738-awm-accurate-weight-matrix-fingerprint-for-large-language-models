#!/bin/bash
# Setup script - Python package installation for compute node.
# This runs inside the Apptainer container at build time.
set -e

export UV_SYSTEM_PYTHON=1
export UV_BREAK_SYSTEM_PACKAGES=1

# Install Python packages needed for AWM fingerprinting
# Install torch with CUDA support (GPU version for compute nodes)
pip3 install --no-cache-dir \
    torch \
    --index-url https://download.pytorch.org/whl/cu121 \
    numpy scipy scikit-learn safetensors huggingface_hub

echo "Setup complete - AWM dependencies installed"
