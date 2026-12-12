#!/bin/bash
# Gym baseline 'no_lap' (see baseline/lib_baselines.py). Same interface as method/similarity.sh.
set -euo pipefail
exec python3 /home/user/baseline/lib_baselines.py no_lap "$1" "$2"
