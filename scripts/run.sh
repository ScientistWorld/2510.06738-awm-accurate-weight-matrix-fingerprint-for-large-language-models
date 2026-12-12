#!/bin/bash
# Hardening verification job (final iteration). Each step saves its outputs
# under hardening/ as it finishes; a failing step does not stop later steps.
#
#   1. output-preservation self-test of the evaluator's weight transforms
#   2. official train scores   (scripts/evaluate_train.sh, no arguments)
#   3. official test scores    (scripts/evaluate_test.sh,  no arguments)
#   4. hidden test: reference, baselines, variants and shortcut probes (verbose)
#   5. hidden test re-drawn with a second panel seed (noise check, subset)
#   6. train panel: same set as step 4 (verbose)
set -uo pipefail
cd /home/user
export PYTHONUNBUFFERED=1
H=hardening
J=$H/joblogs
mkdir -p "$J"
step() { echo; echo "=== [$(date '+%F %T')] $*"; }

step "0. environment"
nvidia-smi || true
python3 -c "import torch, safetensors, scipy, numpy; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
df -h /tmp /home/user | cat
free -g || true

step "1. manipulation self-test"
python3 $H/verify_manipulations.py 2>&1 | tee $J/verify_manipulations.log

step "2. official train scores"
bash scripts/evaluate_train.sh 2>&1 | tee $J/train_official.log
cp scoring/scores_train.json $H/scores_train_official.json

step "3. official test scores"
bash scripts/evaluate_test.sh 2>&1 | tee $J/test_official.log
cp scoring/scores_test.json $H/scores_test_official.json
cp scoring/scores_test.json scoring/scores.json

ALL=(method)
for d in baseline/*/ $H/methods/awm_diag/ $H/methods/*/; do
    d=${d%/}
    [ -f "$d/similarity.sh" ] || continue
    case " ${ALL[*]} " in *" $d "*) continue ;; esac
    ALL+=("$d")
done
echo "method set: ${ALL[*]}"

step "4. hidden test, all methods"
AWM_EVAL_VERBOSE=1 python3 eval/test/evaluate.py "${ALL[@]}" 2>&1 | tee $J/test_all.log
cp scoring/scores_test.json $H/scores_test_all.json
grep '^PAIRSCORES ' $J/test_all.log | sed 's/^PAIRSCORES //' > $H/pairs_test_all.jsonl
cp $H/scores_test_official.json scoring/scores_test.json

step "5. hidden test with a second panel seed (noise check)"
S=$H/.seed_eval
rm -rf "$S"; mkdir -p "$S"
cp eval/test/evaluate.py eval/test/manipulate.py eval/test/models.json "$S/"
sed -i -e 's/^PANEL_SEED = .*/PANEL_SEED = 0x2B9D41C3/' \
       -e 's#^OUTPUT_PATH = .*#OUTPUT_PATH = WORKSPACE / "hardening" / "scores_test_seed2.json"#' "$S/evaluate.py"
grep -n '^PANEL_SEED\|^OUTPUT_PATH' "$S/evaluate.py"
SUB=(method baseline/biased_cka baseline/biased_rbf baseline/huref baseline/no_lap $H/methods/pro
     $H/methods/max_lap_pro $H/methods/gated_pro_0.3 $H/methods/huref_fold $H/methods/cascade_hfold
     $H/methods/awm16 $H/methods/rbf $H/methods/spec $H/methods/embnorm)
AWM_EVAL_VERBOSE=1 python3 "$S/evaluate.py" "${SUB[@]}" 2>&1 | tee $J/test_seed2.log
grep '^PAIRSCORES ' $J/test_seed2.log | sed 's/^PAIRSCORES //' > $H/pairs_test_seed2.jsonl
rm -rf "$S"

step "6. train panel, all methods"
AWM_EVAL_VERBOSE=1 python3 eval/train/evaluate.py "${ALL[@]}" 2>&1 | tee $J/train_all.log
cp scoring/scores_train.json $H/scores_train_all.json
grep '^PAIRSCORES ' $J/train_all.log | sed 's/^PAIRSCORES //' > $H/pairs_train_all.jsonl
cp $H/scores_train_official.json scoring/scores_train.json

step "done"
ls -la $H scoring
