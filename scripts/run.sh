#!/bin/bash
# Job script for AWM evaluation - test run.
#
# Tests AWM method with already-downloaded models (no internet needed).

set -e

cd /home/user

# Setup HuggingFace cache
export HF_HOME=/home/user/shared/hf_cache
export TRANSFORMERS_CACHE=/home/user/shared/hf_cache

echo "=========================================="
echo "AWM Test Run - Job Start"
echo "=========================================="
echo "Date: $(date)"
echo ""

# Test with available models only (skip download - compute nodes have no internet)
echo "=== Step 1: Test AWM method ==="
bash scripts/method.sh

echo ""
echo "=== Step 2: Evaluate results ==="
bash scripts/evaluate.sh

echo ""
echo "=========================================="
echo "Job Complete - $(date)"
echo "=========================================="
