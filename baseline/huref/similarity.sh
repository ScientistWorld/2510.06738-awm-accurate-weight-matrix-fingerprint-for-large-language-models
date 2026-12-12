#!/bin/bash
# Gym baseline 'huref' (see baseline/lib_baselines.py). Same interface as method/similarity.sh.
set -euo pipefail
exec python3 /home/user/baseline/lib_baselines.py huref "$1" "$2"
