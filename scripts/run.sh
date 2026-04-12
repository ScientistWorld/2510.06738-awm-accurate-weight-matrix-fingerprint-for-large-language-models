#!/bin/bash
# Job script for AWM evaluation on CPU (no GPU needed for 1.5B models).
# Runs end-to-end: method -> evaluate -> scores.json.

set -e

cd /home/user

export HF_HOME=/home/user/shared/hf_cache
export TRANSFORMERS_CACHE=/home/user/shared/hf_cache
export PYTHONPATH=/home/user/pylibs:$PYTHONPATH

echo "=========================================="
echo "AWM Evaluation Job - Start"
echo "=========================================="
echo "Date: $(date)"

mkdir -p /home/user/scoring

# Run method on model pairs
echo ""
echo "=== Running AWM method ==="
bash scripts/method.sh

echo ""
echo "=== Running evaluation ==="
bash scripts/evaluate.sh

echo ""
echo "=========================================="
echo "Job Complete - $(date)"
echo "=========================================="