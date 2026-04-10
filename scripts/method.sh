#!/bin/bash
# Run the AWM method on model pairs.
#
# Evaluates positive pairs (same family, same architecture) and negative pairs
# (different families), computes similarity, and writes results to scoring/results.json.

set -e

cd /home/user

export HF_HOME=/home/user/shared/hf_cache
export TRANSFORMERS_CACHE=/home/user/shared/hf_cache
export PYTHONPATH=/home/user/pylibs:$PYTHONPATH

mkdir -p /home/user/scoring

python3 -c "
import sys
sys.path.insert(0, '/home/user')

from method.awm import awm_similarity, load_all_weights_from_dir, get_attention_weights
import json
import os

# Model paths
MODELS = {
    'Qwen2.5-1.5B': '/home/user/data/Qwen2.5-1.5B',
    'Qwen2.5-1.5B-Instruct': '/home/user/shared/models/Qwen2.5-1.5B-Instruct',
    'Qwen3-1.7B': '/home/user/shared/models/Qwen3-1.7B',
    'TinyLlama-1.1B': '/home/user/data/TinyLlama-1.1B',
}

def check_model(path):
    if os.path.isdir(path):
        files = os.listdir(path)
        safetensors = [f for f in files if f.endswith('.safetensors') or f.endswith('.bin')]
        return len(safetensors) > 0
    return False

print('Checking available models...')
available = {name: check_model(path) for name, path in MODELS.items()}
print(f'Available: {available}')

# Define pairs
# Positive: same family, same architecture
positive_pairs = [
    ('Qwen2.5-1.5B', 'Qwen2.5-1.5B-Instruct'),  # Same family, same arch
]

# Negative: different families
negative_pairs = [
    ('Qwen2.5-1.5B', 'TinyLlama-1.1B'),          # Different family
    ('Qwen2.5-1.5B-Instruct', 'TinyLlama-1.1B'), # Different family
]

# Build final pair list
pairs = []
for m1, m2 in positive_pairs:
    if available.get(m1) and available.get(m2):
        pairs.append((MODELS[m1], MODELS[m2], 'positive', m1, m2))
        print(f'  POSITIVE: {m1} vs {m2}')
    else:
        print(f'  SKIP positive (not available): {m1} ({available.get(m1)}) vs {m2} ({available.get(m2)})')

for m1, m2 in negative_pairs:
    if available.get(m1) and available.get(m2):
        pairs.append((MODELS[m1], MODELS[m2], 'negative', m1, m2))
        print(f'  NEGATIVE: {m1} vs {m2}')
    else:
        print(f'  SKIP negative (not available): {m1} ({available.get(m1)}) vs {m2} ({available.get(m2)})')

print(f'\nEvaluating {len(pairs)} pairs total')

if not pairs:
    print('ERROR: No valid model pairs found. Run download.sh first.')
    sys.exit(1)

device = 'cuda' if __import__('torch').cuda.is_available() else 'cpu'
print(f'Using device: {device}')

results = []
for m1_path, m2_path, label, m1_name, m2_name in pairs:
    print(f'\nProcessing: {m1_name} vs {m2_name} [{label}]')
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
print(f'\nResults saved to {results_path}')

# Compute and print metrics
from eval.evaluate import evaluate_pairs, load_results
metrics = evaluate_pairs(load_results(results_path))
print(f'\n=== Evaluation Metrics ===')
print(f'AUC: {metrics.get(\"auc\", 0):.4f}')
print(f'pAUC (FPR<0.05): {metrics.get(\"pauc\", 0):.4f}')
print(f'TPR@1%FPR: {metrics.get(\"tpr_at_1pct_fpr\", 0):.4f}')
print(f'Avg |Z|: {metrics.get(\"avg_z_score\", 0):.4f}')
print(f'Avg positive sim: {metrics.get(\"avg_positive_similarity\", 0):.4f}')
print(f'Avg negative sim: {metrics.get(\"avg_negative_similarity\", 0):.4f}')
"
