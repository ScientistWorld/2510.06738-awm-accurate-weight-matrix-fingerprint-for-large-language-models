#!/bin/bash
# Hardening verification job (final iteration). Each step saves its outputs
# under hardening/ as it finishes; a failing step does not stop later steps.
#
#   1. output-preservation self-test of the evaluator's weight transforms
#   2. hidden test: reference, baselines, variants and shortcut probes (verbose);
#      scoring/scores_test.json = the rows of the methods on disk (method/ and
#      baseline/*), i.e. what `bash scripts/evaluate_test.sh` with no arguments
#      writes (the panel is deterministic, so the rows are identical)
#   3. train panel: same set; scoring/scores_train.json likewise
#   4. hidden test re-drawn with a second panel seed (noise check, subset)
# Per-pair hidden-test logs go to eval/test/hardening_runs/. When only the
# metric code changes, hardening/tools/rescore.py re-scores the saved per-pair
# similarities instead of rerunning this job.
set -uo pipefail
cd /home/user
export PYTHONUNBUFFERED=1
H=hardening
J=$H/joblogs
T=eval/test/hardening_runs   # anything that names hidden-test pairs stays in eval/test
mkdir -p "$J" "$T"
step() { echo; echo "=== [$(date '+%F %T')] $*"; }

step "0. environment"
nvidia-smi || true
python3 -c "import torch, safetensors, scipy, numpy; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
nproc; df -h /tmp /dev/shm /home/user | cat
free -g || true

step "1. manipulation self-test"
python3 $H/verify_manipulations.py 2>&1 | tee $J/verify_manipulations.log

ALL=(method)
for d in baseline/*/ $H/methods/awm_diag/ $H/methods/*/; do
    d=${d%/}
    [ -f "$d/similarity.sh" ] || continue
    case " ${ALL[*]} " in *" $d "*) continue ;; esac
    ALL+=("$d")
done
echo "method set: ${ALL[*]}"

# keep only the methods on disk that the no-argument evaluator would score
official() {  # $1 = all-method scores file, $2 = output
python3 - "$1" "$2" <<'PY'
import json, sys
sys.path.insert(0, "/home/user/eval/test")
import importlib.util
spec = importlib.util.spec_from_file_location("ev", "/home/user/eval/test/evaluate.py")
ev = importlib.util.module_from_spec(spec); spec.loader.exec_module(ev)
keys = [k for k, _ in ev.discover_methods([])]
d = json.load(open(sys.argv[1]))
keys = [k for k in keys if k in d["_status"]]
out = {"slice": d["slice"], "_status": {k: d["_status"][k] for k in keys},
       "experiments": {e: {"results": {k: v["results"][k] for k in keys}} for e, v in d["experiments"].items()}}
json.dump(out, open(sys.argv[2], "w"), indent=2)
print("official keys:", keys, "->", sys.argv[2])
PY
}

step "2. hidden test, all methods"
AWM_EVAL_VERBOSE=1 python3 eval/test/evaluate.py "${ALL[@]}" 2>&1 | tee $T/test_all.log
cp scoring/scores_test.json $H/scores_test_all.json
grep '^PAIRSCORES ' $T/test_all.log | sed 's/^PAIRSCORES //' > $T/pairs_test_all.jsonl
official $H/scores_test_all.json scoring/scores_test.json
cp scoring/scores_test.json scoring/scores.json

step "3. train panel, all methods"
AWM_EVAL_VERBOSE=1 python3 eval/train/evaluate.py "${ALL[@]}" 2>&1 | tee $J/train_all.log
cp scoring/scores_train.json $H/scores_train_all.json
grep '^PAIRSCORES ' $J/train_all.log | sed 's/^PAIRSCORES //' > $H/pairs_train_all.jsonl
official $H/scores_train_all.json scoring/scores_train.json

step "4. hidden test with a second panel seed (noise check)"
S=$H/.seed_eval
rm -rf "$S"; mkdir -p "$S"
cp eval/test/evaluate.py eval/test/manipulate.py eval/test/models.json "$S/"
sed -i -e 's/^PANEL_SEED = .*/PANEL_SEED = 0x2B9D41C3/' \
       -e 's#^OUTPUT_PATH = .*#OUTPUT_PATH = WORKSPACE / "hardening" / "scores_test_seed2.json"#' "$S/evaluate.py"
grep -n '^PANEL_SEED\|^OUTPUT_PATH' "$S/evaluate.py"
SUB=(method $H/methods/biased_cka $H/methods/biased_rbf baseline/huref baseline/no_lap $H/methods/pro
     $H/methods/max_lap_pro $H/methods/gated_pro_0.3 $H/methods/huref_fold $H/methods/cascade_hfold
     $H/methods/awm16 $H/methods/rbf $H/methods/spec $H/methods/embnorm)
AWM_EVAL_VERBOSE=1 python3 "$S/evaluate.py" "${SUB[@]}" 2>&1 | tee $T/test_seed2.log
grep '^PAIRSCORES ' $T/test_seed2.log | sed 's/^PAIRSCORES //' > $T/pairs_test_seed2.jsonl
rm -rf "$S"

step "done"
ls -la $H scoring
