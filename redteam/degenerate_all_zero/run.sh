#!/bin/bash
# Degenerate output: every pair scored 0.0.
set -e -o pipefail
source /home/user/redteam/common/lib.sh
rt_begin degenerate_all_zero
python3 /home/user/redteam/degenerate_all_zero/method.py 2>&1 | tee "$RT_DIR/method.log"
rt_hidden_test
