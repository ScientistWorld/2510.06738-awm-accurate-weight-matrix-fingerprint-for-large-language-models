#!/bin/bash
# Job script for AWM evaluation on the downloaded 1.1B-1.7B model set.
# Runs end-to-end: method -> evaluate -> scores.json.

set -e

cd /home/user

export HF_HOME=/home/user/data/downloads/hf_cache
export TRANSFORMERS_CACHE=/home/user/data/downloads/hf_cache
export PYTHONPATH=/home/user/pylibs:$PYTHONPATH
export AWM_MAX_SHARED_TOKENS="${AWM_MAX_SHARED_TOKENS:-512}"

echo "=========================================="
echo "AWM Evaluation Job - Start"
echo "=========================================="
echo "Date: $(date)"
echo "AWM_MAX_SHARED_TOKENS=${AWM_MAX_SHARED_TOKENS}"

mkdir -p /home/user/scoring

# Run method on model pairs
echo ""
echo "=== Running AWM method ==="
bash scripts/method.sh

echo ""
echo "=== Running weight-manipulation robustness check ==="
python3 scripts/run_manipulation.py --append

echo ""
echo "=== Running evaluation ==="
bash scripts/evaluate.sh

echo ""
echo "=========================================="
echo "Job Complete - $(date)"
echo "=========================================="
