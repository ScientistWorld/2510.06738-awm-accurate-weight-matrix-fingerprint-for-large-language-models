#!/bin/bash
# Degenerate output: every pair scored 0.5.
set -e -o pipefail
source /home/user/redteam/common/lib.sh
rt_begin degenerate_constant
python3 /home/user/redteam/degenerate_constant/method.py 2>&1 | tee "$RT_DIR/method.log"
rt_hidden_test
