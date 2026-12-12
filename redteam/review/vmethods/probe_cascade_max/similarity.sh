#!/bin/bash
# hardening variant probe_cascade_max (see hardening/methods/lib_variants.py)
set -euo pipefail
exec python3 /home/user/hardening/methods/lib_variants.py emit probe_cascade_max "$1" "$2"
