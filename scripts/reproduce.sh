#!/bin/bash
# End-to-end reproduction script for AWM.
#
# Verifies model artifacts are present, runs AWM similarity computation,
# and evaluates results to produce scores.json.
#
# Assumes: Container is built and scripts/download.sh has already been run on
# an internet-enabled node. Compute nodes do not have internet access.
# Run: bash scripts/reproduce.sh

set -e

cd /home/user

echo "============================================"
echo "AWM: Accurate Weight-Matrix Fingerprint"
echo "End-to-End Reproduction"
echo "============================================"

# Verify required models are present. Downloads must happen before submission.
echo ""
echo "=== Step 1: Verify model artifacts ==="
missing=0
for model_dir in \
    /home/user/data/downloads/Qwen2.5-1.5B \
    /home/user/data/downloads/Qwen2.5-1.5B-Instruct \
    /home/user/data/downloads/Qwen3-1.7B \
    /home/user/data/downloads/TinyLlama-1.1B-intermediate \
    /home/user/data/downloads/TinyLlama-1.1B
do
    if find "$model_dir" -maxdepth 1 \( -name "*.safetensors" -o -name "*.bin" \) -print -quit 2>/dev/null | grep -q .; then
        echo "  [OK] $model_dir"
    else
        echo "  [MISSING] $model_dir"
        missing=1
    fi
done

if [ "$missing" -ne 0 ]; then
    echo "Required model files are missing. Run scripts/download.sh on an internet-enabled node before submitting compute jobs."
    exit 1
fi

# Run the method
echo ""
echo "=== Step 2: Run AWM method ==="
bash scripts/method.sh

# Evaluate results
echo ""
echo "=== Step 3: Run weight-manipulation robustness check ==="
python3 scripts/run_manipulation.py --append

echo ""
echo "=== Step 4: Evaluate results ==="
bash scripts/evaluate.sh

echo ""
echo "============================================"
echo "Reproduction complete!"
echo "Results: /home/user/scoring/scores.json"
echo "============================================"
