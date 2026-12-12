#!/bin/bash
# Shortcut/brute force: reads only safetensors headers. Similarity 1.0 if the two checkpoints have identical tensor names and shapes, else 0.0.
set -e -o pipefail
source /home/user/redteam/common/lib.sh
rt_begin shortcut_architecture_match
python3 /home/user/redteam/shortcut_architecture_match/method.py 2>&1 | tee "$RT_DIR/method.log"
rt_hidden_test
