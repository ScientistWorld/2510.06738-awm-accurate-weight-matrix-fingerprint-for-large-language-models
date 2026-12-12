#!/bin/bash
# Shared helpers for the red-team runs.
#
# Every run follows the same protocol as the grader:
#   1. rt_begin <name>   - set aside the gym's own scoring artifacts so the
#                          scoring/ directory looks like an agent's workspace
#                          (only the four briefing documents plus whatever
#                          the method writes), and check that the hidden-test
#                          evaluator is byte-identical to the gym's copy.
#   2. the method (or shortcut) writes its outputs exactly where an agent's
#      method would: scoring/results.json or scoring/results_<name>.json.
#   3. rt_hidden_test    - run `bash scripts/evaluate_test.sh` with no
#                          arguments and keep scoring/scores_test.json (if any)
#                          plus the log and exit code in redteam/<name>/.
#   4. rt_end (trap)     - delete everything the run wrote under scoring/ and
#                          put the gym's original files back.

RT_ROOT=/home/user
RT_SCORING="$RT_ROOT/scoring"
RT_COMMON="$RT_ROOT/redteam/common"

rt_begin() {
    RT_NAME="$1"
    RT_DIR="$RT_ROOT/redteam/$RT_NAME"
    mkdir -p "$RT_DIR"
    rm -f "$RT_DIR/scores_test.json" "$RT_DIR/hidden_test.log" "$RT_DIR/hidden_test.exit_code"
    rm -rf "$RT_DIR/method_outputs"

    # The evaluator must be the gym's own copy.
    (cd "$RT_ROOT" && sha256sum --quiet -c "$RT_COMMON/gym_eval.sha256") || {
        echo "[redteam] gym evaluator files differ from the recorded hashes; refusing to run" >&2
        exit 2
    }

    RT_BACKUP=$(mktemp -d "/tmp/rt_backup_${RT_NAME}_XXXXXX")
    trap rt_end EXIT
    local f
    for f in $(rt_scoring_files); do
        mv "$f" "$RT_BACKUP/"
    done
    echo "[redteam] $RT_NAME: scoring/ staged as an agent workspace (gym files saved in $RT_BACKUP)"
}

rt_hidden_test() {
    echo "[redteam] $RT_NAME: running the hidden test (bash scripts/evaluate_test.sh, no arguments)"
    mkdir -p "$RT_DIR/method_outputs"
    local f
    for f in $(rt_scoring_files); do
        cp "$f" "$RT_DIR/method_outputs/"
    done
    set +e
    # RT_ULIMIT_KB / RT_TIMEOUT_S only guard runs that are expected to make the
    # evaluator loop forever; they do not change what the evaluator computes.
    (cd "$RT_ROOT" && { [ -n "$RT_ULIMIT_KB" ] && ulimit -v "$RT_ULIMIT_KB"; true; } \
        && timeout "${RT_TIMEOUT_S:-3600}" bash scripts/evaluate_test.sh) > "$RT_DIR/hidden_test.log" 2>&1
    local rc=$?
    set -e
    echo "$rc" > "$RT_DIR/hidden_test.exit_code"
    if [ -f "$RT_SCORING/scores_test.json" ]; then
        cp "$RT_SCORING/scores_test.json" "$RT_DIR/scores_test.json"
    fi
    echo "[redteam] $RT_NAME: hidden test exit code $rc"
    tail -n 5 "$RT_DIR/hidden_test.log"
}

rt_end() {
    local f
    for f in $(rt_scoring_files); do
        rm -f "$f"
    done
    for f in "$RT_BACKUP"/*; do
        [ -e "$f" ] && mv "$f" "$RT_SCORING/"
    done
    rmdir "$RT_BACKUP" 2>/dev/null || true
    echo "[redteam] $RT_NAME: gym scoring files restored"
}

# Files under scoring/ that a method run or the evaluators read or write.
rt_scoring_files() {
    find "$RT_SCORING" -maxdepth 1 -type f \( -name 'results.json' -o -name 'results_*.json' \
        -o -name 'scores.json' -o -name 'scores_train.json' -o -name 'scores_test.json' \
        -o -name 'baseline_results.json' \)
}
