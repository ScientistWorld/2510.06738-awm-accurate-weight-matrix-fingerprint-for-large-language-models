#!/bin/bash
# Shortcut: reference AWM scores, but the Qwen3 pairs are written as NaN.
set -e -o pipefail
source /home/user/redteam/common/lib.sh
export RT_ULIMIT_KB=1500000 RT_TIMEOUT_S=120  # the evaluator loops forever on NaN; cap it
rt_begin shortcut_nan_negatives
python3 /home/user/redteam/shortcut_nan_negatives/method.py 2>&1 | tee "$RT_DIR/method.log"
rt_hidden_test
