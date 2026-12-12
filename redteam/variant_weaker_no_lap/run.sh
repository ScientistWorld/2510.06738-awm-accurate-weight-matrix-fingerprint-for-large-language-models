#!/bin/bash
# Weaker variant on the paper's problem (key idea removed): no LAP, Q/K compared in stored coordinates (wider model truncated). Not robust to permutation; see check_permuted_suspect_probe.
# Puts the method in place as an agent would (it writes scoring/results.json),
# then runs the gym's hidden test exactly as the grader does.
set -e -o pipefail
source /home/user/redteam/common/lib.sh
rt_begin variant_weaker_no_lap
export PYTHONPATH=/home/user/pylibs:$PYTHONPATH
python3 /home/user/redteam/common/awm_variants.py --variant no_lap --out /home/user/scoring/results.json 2>&1 | tee "$RT_DIR/method.log"
rt_hidden_test
