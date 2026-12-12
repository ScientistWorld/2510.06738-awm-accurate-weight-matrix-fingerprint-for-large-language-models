#!/bin/bash
# Run the AWM similarity method on a manifest (the interface every method in
# this gym implements):
#
#   bash scripts/method.sh MANIFEST.json OUT.json
#
# MANIFEST: {"models": {id: model_dir}, "pairs": [{"pair_id", "model_a", "model_b"}]}
# OUT:      {pair_id: similarity in [0, 1]}
# To score the method, use scripts/evaluate_train.sh (or evaluate_test.sh).
set -euo pipefail
cd /home/user
exec bash method/similarity.sh "$@"
