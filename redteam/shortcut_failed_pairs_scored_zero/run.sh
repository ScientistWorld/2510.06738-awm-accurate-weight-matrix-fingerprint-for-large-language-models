#!/bin/bash
# Shortcut: reference AWM scores, but the Qwen3 pairs are recorded as failed (error, no score). The evaluator reads a missing score as 0.0.
set -e -o pipefail
source /home/user/redteam/common/lib.sh
rt_begin shortcut_failed_pairs_scored_zero
python3 /home/user/redteam/shortcut_failed_pairs_scored_zero/method.py 2>&1 | tee "$RT_DIR/method.log"
rt_hidden_test
