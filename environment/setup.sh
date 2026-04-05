#!/bin/bash
# Install Python packages into Apptainer container.
set -e

python3 -m pip install --no-cache-dir --break-system-packages \
    torch \
    numpy \
    scipy \
    scikit-learn \
    safetensors \
    huggingface_hub
