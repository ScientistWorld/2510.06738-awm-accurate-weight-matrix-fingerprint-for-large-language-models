#!/bin/bash
# End-to-end reproduction script for AWM.
#
# Downloads models (if missing), runs AWM similarity computation,
# and evaluates results to produce scores.json.
#
# Assumes: Container is built, HuggingFace cache accessible.
# Run: bash scripts/reproduce.sh

set -e

cd /home/user

echo "============================================"
echo "AWM: Accurate Weight-Matrix Fingerprint"
echo "End-to-End Reproduction"
echo "============================================"

# Download any missing models
echo ""
echo "=== Step 1: Download models ==="
bash scripts/download.sh

# Run the method
echo ""
echo "=== Step 2: Run AWM method ==="
bash scripts/method.sh

# Evaluate results
echo ""
echo "=== Step 3: Evaluate results ==="
bash scripts/evaluate.sh

echo ""
echo "============================================"
echo "Reproduction complete!"
echo "Results: /home/user/scoring/scores.json"
echo "============================================"
