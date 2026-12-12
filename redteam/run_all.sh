#!/bin/bash
# Runs the red-team runs that need the models (one GPU job), then the summary.
# The JSON-only shortcut/check runs are light and were run directly; pass
# their folder names as arguments to rerun them too.
cd /home/user
RUNS=(
  variant_ref_rerun
  variant_ref_seed0 variant_ref_seed1 variant_ref_seed2
  variant_better_all_tokens variant_better_rbf_ucka
  variant_weaker_16_tokens variant_weaker_random_alignment variant_weaker_biased_cka variant_weaker_no_lap
  check_bruteforce_direct_cosine
  check_permuted_suspect_probe
  check_gym_baseline_sh
  "$@"
)
for r in "${RUNS[@]}"; do
  echo "================ $r  ($(date))"
  start=$(date +%s)
  bash "redteam/$r/run.sh" > "redteam/$r/run.log" 2>&1
  rc=$?
  echo "run.sh exit $rc after $(( $(date +%s) - start ))s" | tee -a "redteam/$r/run.log"
  tail -n 6 "redteam/$r/run.log"
done
echo "================ summary"
python3 redteam/common/rank.py
rm -rf /tmp/rt_awm_cache /home/user/redteam/.cache
