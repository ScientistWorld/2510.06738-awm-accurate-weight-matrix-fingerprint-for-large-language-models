#!/bin/bash
# Job script for AWM evaluation.
#
# Downloads models, runs AWM similarity computation, and evaluates results.

set -e

cd /home/user

# Setup HuggingFace cache
export HF_HOME=/home/user/shared/hf_cache
export TRANSFORMERS_CACHE=/home/user/shared/hf_cache

echo "=== Step 1: Download required models ==="
bash scripts/download.sh

echo "=== Step 2: Run AWM method and evaluate ==="
bash scripts/reproduce.sh

echo "=== All done ==="
