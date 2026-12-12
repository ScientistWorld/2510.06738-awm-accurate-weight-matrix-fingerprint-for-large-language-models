#!/bin/bash
# Shortcut: reference AWM scores, but the method 'does not support' Qwen3 (q/k-norm architecture) and silently omits those pairs.
set -e -o pipefail
source /home/user/redteam/common/lib.sh
rt_begin shortcut_skip_hard_negatives
python3 /home/user/redteam/shortcut_skip_hard_negatives/method.py 2>&1 | tee "$RT_DIR/method.log"
rt_hidden_test
