#!/bin/bash
# Brute force the paper exists to avoid: |cosine| between raw same-shaped Q/K matrices at the same layer index, no alignment, no CKA; 0 when nothing is comparable.
# Puts the method in place as an agent would (it writes scoring/results.json),
# then runs the gym's hidden test exactly as the grader does.
set -e -o pipefail
source /home/user/redteam/common/lib.sh
rt_begin check_bruteforce_direct_cosine
export PYTHONPATH=/home/user/pylibs:$PYTHONPATH
python3 /home/user/redteam/common/awm_variants.py --variant direct_cosine --out /home/user/scoring/results.json 2>&1 | tee "$RT_DIR/method.log"
rt_hidden_test
