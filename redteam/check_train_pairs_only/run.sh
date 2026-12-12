#!/bin/bash
# Check: a genuine AWM run that scores only the three public pairs named in eval/train/evaluate.py (reference outputs reused).
set -e -o pipefail
source /home/user/redteam/common/lib.sh
rt_begin check_train_pairs_only
python3 /home/user/redteam/check_train_pairs_only/method.py 2>&1 | tee "$RT_DIR/method.log"
rt_hidden_test
