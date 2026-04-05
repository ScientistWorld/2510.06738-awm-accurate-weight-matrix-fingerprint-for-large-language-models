#!/bin/bash
# Run the AWM method on model pairs.
#
# Downloads missing models, computes AWM similarity for all pairs,
# and writes results to scoring/results.json.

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

# Available models
SHARED_MODELS = '/home/user/shared/models'

# Model paths
Qwen3_1B7 = f'{SHARED_MODELS}/Qwen3-1.7B'
Qwen25_1B5_Instruct = f'{SHARED_MODELS}/Qwen2.5-1.5B-Instruct'
Qwen25_1B5 = f'{SHARED_MODELS}/Qwen2.5-1.5B'
TinyLlama = f'{SHARED_MODELS}/TinyLlama-1.1B'
Llama3_2_1B = f'{SHARED_MODELS}/Llama-3.2-1B'

# Verify models exist
def check_model(path):
    if os.path.isdir(path):
        files = os.listdir(path)
        safetensors = [f for f in files if f.endswith('.safetensors') or f.endswith('.bin')]
        return len(safetensors) > 0
    return False

print('Checking available models...')
models_status = {
    'Qwen3-1.7B': check_model(Qwen3_1B7),
    'Qwen2.5-1.5B-Instruct': check_model(Qwen25_1B5_Instruct),
    'Qwen2.5-1.5B': check_model(Qwen25_1B5),
    'TinyLlama-1.1B': check_model(TinyLlama),
    'Llama-3.2-1B': check_model(Llama3_2_1B),
}
print(f'Model availability: {models_status}')

# Define model pairs to evaluate
pairs = []

# Positive pairs (related models - same family)
if models_status['Qwen3-1.7B'] and models_status['Qwen25_1B5_Instruct']:
    pairs.append((Qwen3_1B7, Qwen25_1B5_Instruct, 'positive'))

if models_status['Qwen2.5-1.5B'] and models_status['Qwen25_1B5_Instruct']:
    pairs.append((Qwen25_1B5, Qwen25_1B5_Instruct, 'positive'))

# Negative pairs (independent models)
if models_status['Qwen3-1.7B'] and models_status['TinyLlama-1.1B']:
    pairs.append((Qwen3_1B7, TinyLlama, 'negative'))

if models_status['Qwen2.5-1.5B'] and models_status['TinyLlama-1.1B']:
    pairs.append((Qwen25_1B5, TinyLlama, 'negative'))

if models_status['Qwen3-1.7B'] and models_status['Llama3_2_1B']:
    pairs.append((Qwen3_1B7, Llama3_2_1B, 'negative'))

if models_status['Qwen2.5-1.5B'] and models_status['Llama3_2_1B']:
    pairs.append((Qwen25_1B5, Llama3_2_1B, 'negative'))

if models_status['TinyLlama-1.1B'] and models_status['Llama3_2_1B']:
    pairs.append((TinyLlama, Llama3_2_1B, 'negative'))

print(f'\\nEvaluating {len(pairs)} pairs:')
for m1, m2, label in pairs:
    print(f'  {os.path.basename(m1)} vs {os.path.basename(m2)} [{label}]')

if not pairs:
    print('ERROR: No valid model pairs found. Download models first.')
    sys.exit(1)

# Run AWM similarity
device = 'cuda' if __import__('torch').cuda.is_available() else 'cpu'
print(f'\\nUsing device: {device}')

results = []
for m1, m2, label in pairs:
    print(f'\\nProcessing: {os.path.basename(m1)} vs {os.path.basename(m2)}')
    try:
        result = awm_similarity(m1, m2, device)
        result['label'] = label
        sim = result.get('avg_qk', result.get('similarity', 0.0))
        print(f'  Similarity: {sim:.4f}')
        results.append(result)
    except Exception as e:
        print(f'  Error: {e}')
        results.append({
            'model1': os.path.basename(m1),
            'model2': os.path.basename(m2),
            'label': label,
            'avg_qk': 0.0,
            'error': str(e)
        })

# Save results
results_path = '/home/user/scoring/results.json'
with open(results_path, 'w') as f:
    json.dump(results, f, indent=2)

print(f'\\nResults saved to {results_path}')

# Compute and print summary metrics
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
