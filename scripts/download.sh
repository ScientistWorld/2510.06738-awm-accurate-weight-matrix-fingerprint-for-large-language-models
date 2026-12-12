#!/bin/bash
# Fetch the pinned source checkpoints (config.json, tokenizer.json, weights)
# from the public Hugging Face Hub into data/downloads/<dir>/, verifying every
# file against the sha256 in the registry. Idempotent; resumes partial files.
#
#   eval/train/models.json  train panel (~3.5 GB)
#   eval/test/models.json   hidden-test panel (~30 GB), fetched only if present
#
# Run on a node with internet access before submitting compute jobs.
set -euo pipefail
cd "$(dirname "$0")/.."
regs=(eval/train/models.json)
if [ -f eval/test/models.json ]; then
    regs+=(eval/test/models.json)
fi
python3 scripts/fetch_models.py "${regs[@]}"
