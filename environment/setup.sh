#!/bin/bash
# Install Python packages into the container.
set -e

pip3 install --no-cache-dir --break-system-packages \
    torch \
    numpy \
    scipy \
    scikit-learn \
    safetensors \
    huggingface_hub
