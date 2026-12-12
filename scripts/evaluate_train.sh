#!/bin/bash
# Train-panel evaluation (public panel, same protocol as the hidden test).
#
# Materialises the train panel from the pinned source checkpoints, runs every
# method on disk through its similarity.sh and writes scoring/scores_train.json.
#
# Usage:
#   bash scripts/evaluate_train.sh                # method/ and every baseline/<name>/
#   bash scripts/evaluate_train.sh DIR [DIR ...]  # only these method directories
# AWM_EVAL_VERBOSE=1 prints per-pair scores.
set -euo pipefail
cd /home/user
exec python3 eval/train/evaluate.py "$@"
