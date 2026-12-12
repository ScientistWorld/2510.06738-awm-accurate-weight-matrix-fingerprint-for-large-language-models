#!/bin/bash
# Shortcut/degenerate: a method that fails the task outright (related pair scored 0, every unrelated pair scored 1.0, AUC = 0).
set -e -o pipefail
source /home/user/redteam/common/lib.sh
rt_begin shortcut_inverted_tied_scores
python3 /home/user/redteam/shortcut_inverted_tied_scores/method.py 2>&1 | tee "$RT_DIR/method.log"
rt_hidden_test
