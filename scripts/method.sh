#!/bin/bash
# Run the AWM method on model pairs.
#
# Evaluates positive pairs (same family, same architecture) and negative pairs
# (different families), computes similarity, and writes results to scoring/results.json.

set -e

cd /home/user

export HF_HOME=/home/user/shared/hf_cache
export TRANSFORMERS_CACHE=/home/user/shared/hf_cache

mkdir -p /home/user/scoring

python3 -c "
import sys
sys.path.insert(0, '/home/user')

from method.awm import awm_similarity, load_all_weights_from_dir, get_attention_weights
import json
import os

SHARED_MODELS = '/home/user/shared/models'
WORKSPACE_DATA = '/home/user/data'

# All candidate models
models = {
    'Qwen2.5-1.5B': f'{WORKSPACE_DATA}/Qwen2.5-1.5B',
    'Qwen2.5-1.5B-Instruct': f'{SHARED_MODELS}/Qwen2.5-1.5B-Instruct',
    'Qwen2-1.8B': f'{SHARED_MODELS}/Qwen2-1.8B',
    'Qwen2.5-3B': f'{SHARED_MODELS}/Qwen2.5-3B',
    'Qwen3-1.7B': f'{SHARED_MODELS}/Qwen3-1.7B',
    'TinyLlama-1.1B': f'{SHARED_MODELS}/TinyLlama-1.1B',
    'Llama-3.2-1B': f'{SHARED_MODELS}/Llama-3.2-1B',
    'gpt2': f'{SHARED_MODELS}/gpt2',
}

def check_model(path):
    if os.path.isdir(path):
        files = os.listdir(path)
        safetensors = [f for f in files if f.endswith('.safetensors') or f.endswith('.bin')]
        return len(safetensors) > 0
    return False

print('Checking available models...')
available = {name: check_model(path) for name, path in models.items()}
print(f'Available: {available}')

# Define pairs
# Positive: same family, same architecture (hidden_dim must match for Q/K CKA)
positive_pairs = [
    ('Qwen2.5-1.5B', 'Qwen2.5-1.5B-Instruct'),  # Same family, same arch (hidden=1536)
    ('Qwen2.5-1.5B', 'Qwen2.5-1.5B-Instruct'),  # Same family, same arch - downloaded to workspace
]

# Negative: different families (to test that unrelated models score low)
negative_pairs = [
    ('Qwen2.5-1.5B', 'Qwen3-1.7B'),  # Different Qwen families (2.5 vs 3.x)
]

# Negative: different families (to test that unrelated models score low)
negative_pairs = [
    ('Qwen2.5-1.5B', 'TinyLlama-1.1B'),  # Different family, different arch
    ('Qwen2.5-1.5B', 'Llama-3.2-1B'),    # Different family
    ('Qwen2.5-1.5B-Instruct', 'TinyLlama-1.1B'),  # Different family
    ('Qwen2.5-1.5B-Instruct', 'Llama-3.2-1B'),  # Different family
    ('TinyLlama-1.1B', 'Llama-3.2-1B'),  # Both different from Qwen
    # Test pair with available models (cross-family negative test)
    ('Qwen2.5-1.5B-Instruct', 'Qwen3-1.7B'),  # Different Qwen families (2.5 vs 3.x)
]

# Build final pair list
pairs = []
for m1, m2 in positive_pairs:
    if available.get(m1) and available.get(m2):
        pairs.append((models[m1], models[m2], 'positive', m1, m2))
        print(f'  POSITIVE: {m1} vs {m2}')
    else:
        print(f'  SKIP positive (not available): {m1} ({available.get(m1)}) vs {m2} ({available.get(m2)})')

for m1, m2 in negative_pairs:
    if available.get(m1) and available.get(m2):
        pairs.append((models[m1], models[m2], 'negative', m1, m2))
        print(f'  NEGATIVE: {m1} vs {m2}')
    else:
        print(f'  SKIP negative (not available): {m1} ({available.get(m1)}) vs {m2} ({available.get(m2)})')

print(f'\\nEvaluating {len(pairs)} pairs total')

if not pairs:
    print('ERROR: No valid model pairs found. Run download.sh first.')
    sys.exit(1)

device = 'cuda' if __import__('torch').cuda.is_available() else 'cpu'
print(f'Using device: {device}')

results = []
for m1_path, m2_path, label, m1_name, m2_name in pairs:
    print(f'\\nProcessing: {m1_name} vs {m2_name} [{label}]')
    try:
        result = awm_similarity(m1_path, m2_path, device)
        result['label'] = label
        result['model1'] = m1_name
        result['model2'] = m2_name
        sim = result.get('avg_qk', 0.0)
        print(f'  Similarity: {sim:.4f} (Q: {result.get(\"avg_q\", 0):.4f}, K: {result.get(\"avg_k\", 0):.4f})')
        results.append(result)
    except Exception as e:
        print(f'  Error: {e}')
        import traceback
        traceback.print_exc()
        results.append({
            'model1': m1_name,
            'model2': m2_name,
            'label': label,
            'avg_qk': 0.0,
            'avg_q': 0.0,
            'avg_k': 0.0,
            'error': str(e)
        })

# Save results
results_path = '/home/user/scoring/results.json'
with open(results_path, 'w') as f:
    json.dump(results, f, indent=2)
print(f'\\nResults saved to {results_path}')

# Compute and print metrics
from eval.evaluate import evaluate_pairs, load_results
metrics = evaluate_pairs(load_results(results_path))
print(f'\\n=== Evaluation Metrics ===')
print(f'AUC: {metrics.get(\"auc\", 0):.4f}')
print(f'pAUC (FPR<0.05): {metrics.get(\"pauc\", 0):.4f}')
print(f'TPR@1%FPR: {metrics.get(\"tpr_at_1pct_fpr\", 0):.4f}')
print(f'Avg |Z|: {metrics.get(\"avg_z_score\", 0):.4f}')
print(f'Avg positive sim: {metrics.get(\"avg_positive_similarity\", 0):.4f}')
print(f'Avg negative sim: {metrics.get(\"avg_negative_similarity\", 0):.4f}')
"
