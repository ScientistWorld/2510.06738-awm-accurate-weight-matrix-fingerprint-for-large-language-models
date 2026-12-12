#!/bin/bash
# hardening probe 'biased_cka' (paper Table 4 CKA ablation; see baseline/lib_baselines.py)
set -euo pipefail
exec python3 /home/user/baseline/lib_baselines.py biased_cka "$1" "$2"
