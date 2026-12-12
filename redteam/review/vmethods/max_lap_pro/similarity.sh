#!/bin/bash
# hardening variant max_lap_pro (see hardening/methods/lib_variants.py)
set -euo pipefail
exec python3 /home/user/hardening/methods/lib_variants.py emit max_lap_pro "$1" "$2"
