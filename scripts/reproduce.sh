#!/bin/bash
# End-to-end reproduction: score AWM (method/) and the baselines on the train
# panel and, when the hidden panel is present, on the test panel.
# Assumes scripts/download.sh has been run (compute nodes have no internet).
set -euo pipefail
cd /home/user
bash scripts/evaluate_train.sh
if [ -f eval/test/evaluate.py ]; then
    bash scripts/evaluate_test.sh
    cp scoring/scores_test.json scoring/scores.json
else
    cp scoring/scores_train.json scoring/scores.json
fi
