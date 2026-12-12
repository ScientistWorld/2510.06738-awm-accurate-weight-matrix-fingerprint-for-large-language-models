#!/bin/bash
# Method entry point used by scripts/evaluate_{train,test}.sh:
#   bash method/similarity.sh MANIFEST.json OUT.json
# MANIFEST lists model directories and (model_a, model_b) pairs; OUT must map
# every pair_id to a similarity in [0, 1] (higher = more likely derived).
set -euo pipefail
exec python3 /home/user/method/run_similarity.py "$1" "$2"
