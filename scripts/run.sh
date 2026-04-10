#!/bin/bash
# Job script for AWM evaluation on GPU.
#
# Downloads missing models, runs AWM method on model pairs,
# and evaluates classification performance.

set -e

cd /home/user

# Setup HuggingFace cache
export HF_HOME=/home/user/shared/hf_cache
export TRANSFORMERS_CACHE=/home/user/shared/hf_cache
export PYTHONUNBUFFERED=1

echo "=========================================="
echo "AWM Evaluation Job - Start"
echo "=========================================="
echo "Date: $(date)"
echo "Python: $(which python3)"
echo "PyTorch: $(python3 -c 'import torch; print(torch.__version__, torch.cuda.is_available())')"
echo ""

# Download missing models
echo "=== Step 1: Download missing models ==="
bash scripts/download.sh

echo ""
echo "=== Step 2: Run AWM method ==="
bash scripts/method.sh

echo ""
echo "=== Step 3: Evaluate results ==="
bash scripts/evaluate.sh

echo ""
echo "=========================================="
echo "Job Complete - $(date)"
echo "=========================================="
