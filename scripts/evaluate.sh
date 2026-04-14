#!/bin/bash
# Evaluation script for AWM model fingerprinting.
#
# Computes classification metrics from pairwise similarity results.
# Reads from scoring/results.json, writes to scoring/scores.json.
#
# Usage:
#   bash scripts/evaluate.sh [results_file]
#   bash scripts/evaluate.sh /home/user/scoring/results.json

set -e

cd /home/user

export PYTHONPATH=/home/user/pylibs:$PYTHONPATH

RESULTS_FILE="${1:-/home/user/scoring/results.json}"

if [ ! -f "$RESULTS_FILE" ]; then
    echo "Error: Results file not found: $RESULTS_FILE"
    echo "Run scripts/method.sh first to generate results."
    exit 1
fi

echo "=== AWM Evaluation ==="
echo "Results file: $RESULTS_FILE"

python3 eval/evaluate.py "$RESULTS_FILE"
