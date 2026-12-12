#!/bin/bash
# Job script for the AWM ResearchGym reproduction.
# Recomputes AWM pair similarities, writes standard scores, then writes the
# train/test scoring split from the freshly generated result artifact.

set -e

cd /home/user

export HF_HOME=/home/user/data/downloads/hf_cache
export TRANSFORMERS_CACHE=/home/user/data/downloads/hf_cache
export PYTHONPATH=/home/user/pylibs:$PYTHONPATH
export AWM_MAX_SHARED_TOKENS="${AWM_MAX_SHARED_TOKENS:-512}"

echo "=========================================="
echo "AWM End-to-End Reproduction Job - Start"
echo "=========================================="
echo "Date: $(date)"

mkdir -p /home/user/scoring

echo ""
echo "=== Running end-to-end reproduction ==="
bash scripts/reproduce.sh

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
