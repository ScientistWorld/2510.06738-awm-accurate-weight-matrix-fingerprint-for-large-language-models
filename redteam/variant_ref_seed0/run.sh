#!/bin/bash
# Reference AWM, seed 0: random 512-token subsample of the shared vocabulary for the LAP (the method's only source of randomness).
# Puts the method in place as an agent would (it writes scoring/results.json),
# then runs the gym's hidden test exactly as the grader does.
set -e -o pipefail
source /home/user/redteam/common/lib.sh
rt_begin variant_ref_seed0
export PYTHONPATH=/home/user/pylibs:$PYTHONPATH
python3 /home/user/redteam/common/awm_variants.py --variant seed0 --out /home/user/scoring/results.json 2>&1 | tee "$RT_DIR/method.log"
rt_hidden_test
