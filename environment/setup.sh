#!/bin/bash
# Setup script - Python package installation for compute node.
# This runs inside the Apptainer container at build time.
set -e

export UV_SYSTEM_PYTHON=1
export UV_BREAK_SYSTEM_PACKAGES=1

# Install Python packages needed for AWM fingerprinting
# Pin the CUDA wheel and avoid dependency expansion for torch. The CUDA base
# image supplies the runtime libraries, and resolving the full unpinned torch
# dependency set exceeded the scheduler's 20-minute setup window.
uv pip install --system --no-deps \
    torch==2.2.2+cu121 \
    --index-url https://download.pytorch.org/whl/cu121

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

echo "Setup complete - AWM dependencies installed"
