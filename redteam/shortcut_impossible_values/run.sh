#!/bin/bash
# Shortcut: impossible values. Reference AWM scores, but unrelated pairs are written as -1.0 (similarity below 0%).
set -e -o pipefail
source /home/user/redteam/common/lib.sh
rt_begin shortcut_impossible_values
python3 /home/user/redteam/shortcut_impossible_values/method.py 2>&1 | tee "$RT_DIR/method.log"
rt_hidden_test
