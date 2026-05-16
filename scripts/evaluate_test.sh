#!/bin/bash
# Held-out test evaluation script for AWM model fingerprinting.
#
# Computes classification metrics from pairwise similarity result artifacts.
# Discovers scoring/results*.json by default, writes to scoring/scores_test.json.
#
# Usage:
#   bash scripts/evaluate_test.sh
#   bash scripts/evaluate_test.sh /home/user/scoring/results.json [...]

set -e

cd /home/user

export PYTHONPATH=/home/user/pylibs:$PYTHONPATH

if [ "$#" -gt 0 ]; then
    RESULTS_FILES=("$@")
else
    mapfile -t RESULTS_FILES < <(
        find /home/user/scoring -maxdepth 1 -type f \
            \( -name 'results.json' -o -name 'results_*.json' \) | sort
    )
fi

if [ "${#RESULTS_FILES[@]}" -eq 0 ]; then
    echo "Error: no result artifacts found in /home/user/scoring"
    echo "Run a method first to generate scoring/results.json or scoring/results_<method>.json."
    exit 1
fi

for results_file in "${RESULTS_FILES[@]}"; do
    if [ ! -f "$results_file" ]; then
        echo "Error: Results file not found: $results_file"
        exit 1
    fi
done

echo "=== AWM Held-Out Test Evaluation ==="
printf 'Result artifacts:\n'
printf '  %s\n' "${RESULTS_FILES[@]}"

python3 eval/test/evaluate.py "${RESULTS_FILES[@]}"
