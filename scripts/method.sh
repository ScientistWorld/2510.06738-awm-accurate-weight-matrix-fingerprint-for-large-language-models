#!/bin/bash
# Run the AWM method on model pairs.
#
# Loads each model ONCE into memory, then reuses cached data for all pair comparisons.
# This avoids repeated loading which causes OOM.

set -e

cd /home/user

export HF_HOME=/home/user/data/downloads/hf_cache
export TRANSFORMERS_CACHE=/home/user/data/downloads/hf_cache
export PYTHONPATH=/home/user/pylibs:$PYTHONPATH
export AWM_MAX_SHARED_TOKENS="${AWM_MAX_SHARED_TOKENS:-512}"

mkdir -p /home/user/scoring

python3 scripts/run_awm.py
