#!/bin/bash
# Download all models needed for AWM evaluation.
#
# Estimated total download size: ~13 GB from an empty cache
# Models go to /home/user/data/ (workspace) or /home/user/shared/models/ (shared)
# HuggingFace cache at /home/user/shared/hf_cache
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs. This script is idempotent — safe to run
# multiple times. It skips files that already exist.

set -e

cd /home/user

export HF_HOME=/home/user/shared/hf_cache
export TRANSFORMERS_CACHE=/home/user/shared/hf_cache
export PYTHONPATH=/home/user/pylibs:$PYTHONPATH

echo "=== Downloading models for AWM fingerprinting evaluation ==="

download_if_missing() {
    local model_id="$1"
    local local_dir="$2"
    if [ -d "$local_dir" ]; then
        safetensors=$(find "$local_dir" -name "*.safetensors" -o -name "*.bin" 2>/dev/null | head -1)
        if [ -n "$safetensors" ]; then
            echo "  [SKIP] $model_id already exists"
            return 0
        fi
    fi
    echo "  [DOWNLOAD] $model_id -> $local_dir"
    python3 -c "
import os
from huggingface_hub import snapshot_download
os.makedirs('$local_dir', exist_ok=True)
snapshot_download(
    repo_id='$model_id',
    local_dir='$local_dir',
    allow_patterns=['*.safetensors', '*.bin', 'tokenizer*', '*.json', '*.md', '*.txt', '.gitattributes'],
)
print('  [DONE] $model_id')
" 2>&1 | tail -5
}

# Positive pair: Qwen2.5-1.5B base vs instruct (same family, same arch)
echo ""
echo "--- Positive pair ---"
download_if_missing "Qwen/Qwen2.5-1.5B" "/home/user/data/Qwen2.5-1.5B"
# Qwen2.5-1.5B-Instruct already exists at /home/user/shared/models/Qwen2.5-1.5B-Instruct

# Extra unrelated same-hidden-size model for stricter negative comparisons.
echo ""
echo "--- Negative panel model: Qwen3 ---"
download_if_missing "Qwen/Qwen3-1.7B" "/home/user/shared/models/Qwen3-1.7B"

# Second positive pair: TinyLlama pretrained base vs chat-tuned offspring.
# Stored in workspace data because /home/user/shared/models is read-only in
# this environment.
echo ""
echo "--- Positive pair: TinyLlama ---"
download_if_missing "TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T" "/home/user/data/TinyLlama-1.1B-intermediate"

# Negative pairs: different families (unrelated models)
echo ""
echo "--- Negative pair: TinyLlama ---"
download_if_missing "TinyLlama/TinyLlama-1.1B-Chat-v1.0" "/home/user/data/TinyLlama-1.1B"

echo ""
echo "=== Download complete ==="
ls -la /home/user/data/ 2>/dev/null
