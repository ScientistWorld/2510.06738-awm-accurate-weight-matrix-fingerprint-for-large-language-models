#!/bin/bash
# Gym baseline 'biased_rbf' (see baseline/lib_baselines.py). Same interface as method/similarity.sh.
set -euo pipefail
exec python3 /home/user/baseline/lib_baselines.py biased_rbf "$1" "$2"
