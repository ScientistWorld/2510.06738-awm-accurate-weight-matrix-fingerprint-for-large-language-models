#!/usr/bin/env python3
"""Run AWM method with a scaled positive/negative model-pair panel."""

import sys, gc
sys.path.insert(0, '/home/user')

from method.awm import load_model_data, awm_similarity_from_cache
from eval.evaluate import evaluate_pairs, load_results
import json
import os
import torch

MODELS = {
    'Qwen2.5-1.5B': '/home/user/data/downloads/Qwen2.5-1.5B',
    'Qwen2.5-1.5B-Instruct': '/home/user/data/downloads/Qwen2.5-1.5B-Instruct',
    'Qwen3-1.7B': '/home/user/data/downloads/Qwen3-1.7B',
    'TinyLlama-1.1B-Base': '/home/user/data/downloads/TinyLlama-1.1B-intermediate',
    'TinyLlama-1.1B': '/home/user/data/downloads/TinyLlama-1.1B',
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

# Qwen2.5 base/instruct is the scaled positive pair. TinyLlama provides
# unrelated negatives, including one same-hidden-size comparison with Qwen3.
positive_pairs = [
    ('Qwen2.5-1.5B', 'Qwen2.5-1.5B-Instruct'),  # Same family, same arch (1536)
    ('TinyLlama-1.1B-Base', 'TinyLlama-1.1B'),   # Same family, chat-tuned offspring (2048)
]
negative_pairs = [
    ('Qwen2.5-1.5B', 'TinyLlama-1.1B'),          # Different family, different dim (1536 vs 2048)
    ('Qwen2.5-1.5B-Instruct', 'TinyLlama-1.1B'), # Different family, different dim (1536 vs 2048)
    ('Qwen2.5-1.5B', 'TinyLlama-1.1B-Base'),     # Different family, different dim (1536 vs 2048)
    ('Qwen3-1.7B', 'TinyLlama-1.1B'),           # Different family, same dim (2048) - most stringent negative
    ('Qwen3-1.7B', 'TinyLlama-1.1B-Base'),      # Different family, same dim (2048)
]

pairs = []
for m1, m2 in positive_pairs:
    if available.get(m1) and available.get(m2):
        pairs.append((MODELS[m1], MODELS[m2], 'positive', m1, m2))
        print(f'  POSITIVE: {m1} vs {m2}')
    else:
        print(f'  SKIP positive: {m1} ({available.get(m1)}) vs {m2} ({available.get(m2)})')

for m1, m2 in negative_pairs:
    if available.get(m1) and available.get(m2):
        pairs.append((MODELS[m1], MODELS[m2], 'negative', m1, m2))
        print(f'  NEGATIVE: {m1} vs {m2}')
    else:
        print(f'  SKIP negative: {m1} ({available.get(m1)}) vs {m2} ({available.get(m2)})')

print(f'\nEvaluating {len(pairs)} pairs total')
if not pairs:
    print('ERROR: No valid model pairs found.')
    sys.exit(1)

device = os.environ.get('AWM_DEVICE')
if not device:
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'Device: {device}')
print(f'Max shared tokens for embedding LAP: {os.environ.get("AWM_MAX_SHARED_TOKENS", "1000")}')

print('\n=== Computing similarities ===')
results = []
errors = []
for m1_path, m2_path, label, m1_name, m2_name in pairs:
    gc.collect()
    print(f'\n{m1_name} vs {m2_name} [{label}]', flush=True)
    data1 = None
    data2 = None

    try:
        print(f'  Loading {m1_name}...', flush=True)
        data1 = load_model_data(m1_path)
        print(f'  Loading {m2_name}...', flush=True)
        data2 = load_model_data(m2_path)
        if data1 is None or data2 is None:
            raise RuntimeError('failed to load model data')
        print(
            f'  {m1_name}: {len(data1["weights"])} layers, hidden_dim={data1.get("hidden_dim", "?")}; '
            f'{m2_name}: {len(data2["weights"])} layers, hidden_dim={data2.get("hidden_dim", "?")}',
            flush=True,
        )
        print(f'  Computing similarity...', flush=True)
        result = awm_similarity_from_cache(data1, data2, device)
        print(f'  Done computing similarity', flush=True)
        if 'error' in result:
            raise RuntimeError(result['error'])
        result['label'] = label
        result['model1_path'] = m1_path
        result['model2_path'] = m2_path
        sim = result.get('avg_qk', 0.0)
        print(f'  Similarity: {sim:.4f} (Q={result.get("avg_q",0):.4f}, K={result.get("avg_k",0):.4f})')
    except Exception as e:
        print(f'  ERROR: {e}')
        import traceback
        traceback.print_exc()
        errors.append(f'{m1_name} vs {m2_name}: {e}')
    finally:
        del data1, data2
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if errors:
        break

    results.append(result)

results_path = '/home/user/scoring/results.json'
with open(results_path, 'w') as f:
    json.dump(results, f, indent=2)
print(f'\nResults saved to {results_path}')

if errors:
    print('\nEncountered pair computation errors:')
    for err in errors:
        print(f'  - {err}')
    sys.exit(1)

print('\n=== Evaluation Metrics ===')
metrics = evaluate_pairs(load_results(results_path))
print(f'AUC: {metrics.get("auc", 0):.4f}')
print(f'pAUC (FPR<0.05): {metrics.get("pauc", 0):.4f}')
print(f'TPR@1%FPR: {metrics.get("tpr_at_1pct_fpr", 0):.4f}')
print(f'Avg |Z|: {metrics.get("avg_z_score", 0):.4f}')
print(f'Avg positive sim: {metrics.get("avg_positive_similarity", 0):.4f}')
print(f'Avg negative sim: {metrics.get("avg_negative_similarity", 0):.4f}')
print(f'Num positive: {metrics.get("n_positive_pairs", 0)}')
print(f'Num negative: {metrics.get("n_negative_pairs", 0)}')

print('Run scripts/evaluate.sh to write scoring/scores.json.')
