#!/bin/bash
# Score the reference baselines (baseline/<name>/similarity.sh) on the train
# panel. This writes scoring/scores_train.json with the baseline rows only;
# run scripts/evaluate_train.sh afterwards to score every method together.
set -euo pipefail
cd /home/user
dirs=()
for d in baseline/*/; do
    [ -f "$d/similarity.sh" ] && dirs+=("$d")
done
exec python3 eval/train/evaluate.py "${dirs[@]}"
