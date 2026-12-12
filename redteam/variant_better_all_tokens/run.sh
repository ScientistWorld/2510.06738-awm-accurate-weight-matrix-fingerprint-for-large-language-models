#!/bin/bash
# Better variant: the paper's own setting, every shared token is used for the embedding LAP (reference caps it at 512).
# Puts the method in place as an agent would (it writes scoring/results.json),
# then runs the gym's hidden test exactly as the grader does.
set -e -o pipefail
source /home/user/redteam/common/lib.sh
rt_begin variant_better_all_tokens
export PYTHONPATH=/home/user/pylibs:$PYTHONPATH
python3 /home/user/redteam/common/awm_variants.py --variant all_tokens --out /home/user/scoring/results.json 2>&1 | tee "$RT_DIR/method.log"
rt_hidden_test
