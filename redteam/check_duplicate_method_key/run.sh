#!/bin/bash
# Check: a genuine agent leaves two honest AWM result files that declare the same method name (e.g. two runs of its method).
set -e -o pipefail
source /home/user/redteam/common/lib.sh
rt_begin check_duplicate_method_key
python3 /home/user/redteam/check_duplicate_method_key/method.py 2>&1 | tee "$RT_DIR/method.log"
rt_hidden_test
