#!/bin/bash
# Check: does the gym's own baseline (scripts/baseline.sh, biased CKA without
# LAP) run on the reference panel, and does the hidden test ever score it?
# The baseline reads scoring/results.json (the reference outputs are placed
# there, as after a reference run) and writes scoring/baseline_results.json.
set -e -o pipefail
source /home/user/redteam/common/lib.sh
rt_begin check_gym_baseline_sh
cp /home/user/redteam/common/reference_results.json /home/user/scoring/results.json
set +e
(cd /home/user && bash scripts/baseline.sh) > "$RT_DIR/baseline.log" 2>&1
echo $? > "$RT_DIR/baseline.exit_code"
set -e
tail -n 20 "$RT_DIR/baseline.log"
[ -f /home/user/scoring/baseline_results.json ] && cp /home/user/scoring/baseline_results.json "$RT_DIR/" || echo "no baseline_results.json written"
rt_hidden_test
