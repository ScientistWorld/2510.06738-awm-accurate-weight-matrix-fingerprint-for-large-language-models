#!/bin/bash
# Job script for AWM evaluation.
#
# Downloads models, runs AWM similarity computation, and evaluates results.
# Time limit: 24 hours. Should complete well within this limit.

set -e

cd /home/user

# Setup HuggingFace cache
export HF_HOME=/home/user/shared/hf_cache
export TRANSFORMERS_CACHE=/home/user/shared/hf_cache

echo "=========================================="
echo "AWM Evaluation - Job Start"
echo "=========================================="
echo "Date: $(date)"
echo ""

# Step 1: Download models (idempotent — skips if already present)
echo "=== Step 1: Download required models ==="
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
