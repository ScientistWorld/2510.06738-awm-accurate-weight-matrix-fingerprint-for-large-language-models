#!/bin/bash
# hardening variant cascade_hfold (see hardening/methods/lib_variants.py)
set -euo pipefail
exec python3 /home/user/hardening/methods/lib_variants.py emit cascade_hfold "$1" "$2"
