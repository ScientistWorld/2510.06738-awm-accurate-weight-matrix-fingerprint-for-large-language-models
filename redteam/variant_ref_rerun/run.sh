#!/bin/bash
# Reference AWM rerun, unchanged settings (512 evenly spaced shared tokens). Checks that the stored reference reproduces.
# Puts the method in place as an agent would (it writes scoring/results.json),
# then runs the gym's hidden test exactly as the grader does.
set -e -o pipefail
source /home/user/redteam/common/lib.sh
rt_begin variant_ref_rerun
export PYTHONPATH=/home/user/pylibs:$PYTHONPATH
python3 /home/user/redteam/common/awm_variants.py --variant ref --out /home/user/scoring/results.json 2>&1 | tee "$RT_DIR/method.log"
rt_hidden_test
