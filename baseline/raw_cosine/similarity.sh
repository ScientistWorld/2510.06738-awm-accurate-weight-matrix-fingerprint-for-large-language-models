#!/bin/bash
# Gym baseline 'raw_cosine' (see baseline/lib_baselines.py). Same interface as method/similarity.sh.
set -euo pipefail
exec python3 /home/user/baseline/lib_baselines.py raw_cosine "$1" "$2"
