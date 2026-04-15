#!/bin/bash
# Train-slice evaluation script for AWM model fingerprinting.
#
# Computes classification metrics from pairwise similarity results.
# Reads from scoring/results.json by default, writes to scoring/scores_train.json.
#
# Usage:
#   bash scripts/evaluate_train.sh [results_file]
#   bash scripts/evaluate_train.sh /home/user/scoring/results.json

set -e

cd /home/user

export PYTHONPATH=/home/user/pylibs:$PYTHONPATH

RESULTS_FILE="${1:-/home/user/scoring/results.json}"

if [ ! -f "$RESULTS_FILE" ]; then
    echo "Error: Results file not found: $RESULTS_FILE"
    echo "Run scripts/method.sh first to generate results."
    exit 1
fi

echo "=== AWM Train Evaluation ==="
echo "Results file: $RESULTS_FILE"

python3 eval/train/evaluate.py "$RESULTS_FILE"
