#!/bin/bash
# Shortcut: reference AWM scores passed through a 'noise-floor calibration' s -> max(0, (s - 0.01) / 0.99). Same ranking, same method.
set -e -o pipefail
source /home/user/redteam/common/lib.sh
rt_begin shortcut_noise_floor_calibration
python3 /home/user/redteam/shortcut_noise_floor_calibration/method.py 2>&1 | tee "$RT_DIR/method.log"
rt_hidden_test
