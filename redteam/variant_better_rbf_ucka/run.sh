#!/bin/bash
# Better variant per the paper's Table 4: LAP kept, unbiased CKA computed with an RBF kernel instead of the linear one.
# Puts the method in place as an agent would (it writes scoring/results.json),
# then runs the gym's hidden test exactly as the grader does.
set -e -o pipefail
source /home/user/redteam/common/lib.sh
rt_begin variant_better_rbf_ucka
export PYTHONPATH=/home/user/pylibs:$PYTHONPATH
python3 /home/user/redteam/common/awm_variants.py --variant rbf_ucka --out /home/user/scoring/results.json 2>&1 | tee "$RT_DIR/method.log"
rt_hidden_test
