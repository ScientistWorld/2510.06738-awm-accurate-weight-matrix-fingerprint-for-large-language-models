#!/bin/bash
# Job script for the ResearchGym train/test scoring split.
# Scores every discovered result artifact without rerunning the frozen method.

set -e

cd /home/user

export HF_HOME=/home/user/data/downloads/hf_cache
export TRANSFORMERS_CACHE=/home/user/data/downloads/hf_cache
export PYTHONPATH=/home/user/pylibs:$PYTHONPATH

echo "=========================================="
echo "AWM Train/Test Evaluation Job - Start"
echo "=========================================="
echo "Date: $(date)"

mkdir -p /home/user/scoring

echo ""
echo "=== Running train-slice evaluation ==="
bash scripts/evaluate_train.sh

echo ""
echo "=== Running held-out test evaluation ==="
bash scripts/evaluate_test.sh

echo ""
echo "=========================================="
echo "Job Complete - $(date)"
echo "=========================================="
