#!/bin/bash
# Download all models needed for AWM evaluation.
#
# Estimated total download size: ~8 GB
# Models go to /home/user/shared/models/ (shared across papers)
# HuggingFace cache at /home/user/shared/hf_cache
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs. This script is idempotent — safe to run
# multiple times. It skips files that already exist.

set -e

cd /home/user

export HF_HOME=/home/user/shared/hf_cache
export TRANSFORMERS_CACHE=/home/user/shared/hf_cache

echo "=== Downloading models for AWM fingerprinting evaluation ==="

# Helper function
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
    huggingface-cli download "$model_id" \
        --local-dir "$local_dir" \
        --local-dir-use-symlinks False \
        2>&1 | tail -5
}

# Positive pair: same family, same architecture (hidden_dim=1536, heads=12)
echo ""
echo "--- Positive pair: Qwen2.5-1.5B base + instruct ---"
download_if_missing "Qwen/Qwen2.5-1.5B" "/home/user/shared/models/Qwen2.5-1.5B"
# Qwen2.5-1.5B-Instruct already exists at Qwen2.5-1.5B-Instruct

# Additional Qwen models for more positive pairs
echo ""
echo "--- Additional Qwen models (same family) ---"
download_if_missing "Qwen/Qwen2-1.8B" "/home/user/shared/models/Qwen2-1.8B"
download_if_missing "Qwen/Qwen2.5-3B" "/home/user/shared/models/Qwen2.5-3B"

# Negative pairs: different families (to test that unrelated models score low)
# These have different hidden dimensions so they'll test the dimension-mismatch path
echo ""
echo "--- Negative pair models (different families, different architectures) ---"
download_if_missing "TinyLlama/TinyLlama-1.1B-Chat-v1.0" "/home/user/shared/models/TinyLlama-1.1B"
download_if_missing "meta-llama/Llama-3.2-1B" "/home/user/shared/models/Llama-3.2-1B"
# GPT-2 has hidden=768, heads=12 — same head count as Qwen2.5-1.5B (12 heads) but different hidden dim
download_if_missing "openai-community/gpt2" "/home/user/shared/models/gpt2"

echo ""
echo "=== Download complete ==="
echo "Models available at /home/user/shared/models/"
ls -la /home/user/shared/models/ 2>/dev/null | head -20
