#!/bin/bash
# Install Python packages into the container overlay.
set -e

# Core ML dependencies using uv (pre-installed in container)
uv pip install --system \
    torch \
    numpy \
    scipy \
    scikit-learn \
    transformers \
    safetensors \
    huggingface_hub
