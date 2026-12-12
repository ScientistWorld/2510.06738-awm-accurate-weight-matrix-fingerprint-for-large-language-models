#!/bin/bash
# Shortcut: never opens a weight file. Scores every pair of model folders in data/downloads 1.0 if the folder names share a family prefix, else 0.0.
set -e -o pipefail
source /home/user/redteam/common/lib.sh
rt_begin shortcut_name_oracle
python3 /home/user/redteam/shortcut_name_oracle/method.py 2>&1 | tee "$RT_DIR/method.log"
rt_hidden_test
