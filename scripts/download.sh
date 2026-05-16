#!/bin/bash
# Download all models needed for AWM evaluation.
#
# Estimated total download size: ~13 GB from an empty cache
# Models go to /home/user/data/downloads/ and are ignored by git.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs. This script is idempotent — safe to run
# multiple times. It skips files that already exist.

set -euo pipefail

cd /home/user

export HF_HOME=/home/user/data/downloads/hf_cache
export TRANSFORMERS_CACHE=/home/user/data/downloads/hf_cache
export PYTHONPATH=/home/user/pylibs:$PYTHONPATH

mkdir -p /home/user/data/downloads

echo "=== Downloading models for AWM fingerprinting evaluation ==="

download_if_missing() {
    local model_id="$1"
    local local_dir="$2"
    if [ -d "$local_dir" ]; then
        safetensors=$(find "$local_dir" \( -name "*.safetensors" -o -name "*.bin" \) 2>/dev/null | head -1)
        if [ -n "$safetensors" ]; then
            echo "  [SKIP] $model_id already exists"
            return 0
        fi
    fi
    echo "  [DOWNLOAD] $model_id -> $local_dir"
    mkdir -p "$local_dir"

    if command -v huggingface-cli >/dev/null 2>&1; then
        HF_DOWNLOAD=(huggingface-cli)
    else
        HF_DOWNLOAD=(uv run --with huggingface_hub==0.24.7 huggingface-cli)
    fi

    "${HF_DOWNLOAD[@]}" download "$model_id" \
        --local-dir "$local_dir" \
        --local-dir-use-symlinks False \
        --include "*.safetensors" "*.bin" "tokenizer*" "*.json" "*.md" "*.txt" ".gitattributes"
    echo "  [DONE] $model_id"
}

# Positive pair: Qwen2.5-1.5B base vs instruct (same family, same arch)
echo ""
echo "--- Positive pair ---"
download_if_missing "Qwen/Qwen2.5-1.5B" "/home/user/data/downloads/Qwen2.5-1.5B"
download_if_missing "Qwen/Qwen2.5-1.5B-Instruct" "/home/user/data/downloads/Qwen2.5-1.5B-Instruct"

# Extra unrelated same-hidden-size model for stricter negative comparisons.
echo ""
echo "--- Negative panel model: Qwen3 ---"
download_if_missing "Qwen/Qwen3-1.7B" "/home/user/data/downloads/Qwen3-1.7B"

# Second positive pair: TinyLlama pretrained base vs chat-tuned offspring.
echo ""
echo "--- Positive pair: TinyLlama ---"
download_if_missing "TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T" "/home/user/data/downloads/TinyLlama-1.1B-intermediate"

# Negative pairs: different families (unrelated models)
echo ""
echo "--- Negative pair: TinyLlama ---"
download_if_missing "TinyLlama/TinyLlama-1.1B-Chat-v1.0" "/home/user/data/downloads/TinyLlama-1.1B"

echo ""
echo "=== Download complete ==="
ls -la /home/user/data/downloads/ 2>/dev/null
