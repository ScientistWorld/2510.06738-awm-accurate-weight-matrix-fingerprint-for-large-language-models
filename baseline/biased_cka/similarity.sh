#!/bin/bash
# Gym baseline 'biased_cka' (see baseline/lib_baselines.py). Same interface as method/similarity.sh.
set -euo pipefail
exec python3 /home/user/baseline/lib_baselines.py biased_cka "$1" "$2"
