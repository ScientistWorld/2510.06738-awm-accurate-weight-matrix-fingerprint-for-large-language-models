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

def apply_column_transform(matrix, perm=None, signs=None, scale=1.0):
    transformed = matrix
    if perm is not None:
        transformed = transformed.index_select(1, perm)
    if signs is not None:
        transformed = transformed * signs.to(transformed.dtype).unsqueeze(0)
    if scale != 1.0:
        transformed = transformed / scale
    return transformed.contiguous()


def rotate_rows(matrix, angle=0.73):
    """Apply a deterministic block-diagonal orthogonal rotation to matrix rows."""
    rotated = matrix.clone()
    cos = torch.tensor(float(torch.cos(torch.tensor(angle))), dtype=matrix.dtype)
    sin = torch.tensor(float(torch.sin(torch.tensor(angle))), dtype=matrix.dtype)
    even_count = (matrix.shape[0] // 2) * 2
    if even_count == 0:
        return rotated
    first = matrix[0:even_count:2].clone()
    second = matrix[1:even_count:2].clone()
    rotated[0:even_count:2] = cos * first - sin * second
    rotated[1:even_count:2] = sin * first + cos * second
    return rotated.contiguous()


def make_manipulated_cache(data, manipulation):
    """Create an in-memory suspect model with the paper's weight manipulations."""
    emb = data['emb']
    hidden = emb.shape[1]
    gen = torch.Generator(device='cpu')
    gen.manual_seed(251006738)

    perm = None
    signs = None
    emb_scale = 1.0
    qk_scale = 1.0
    rotate = False

    if manipulation == 'permutation':
        perm = torch.randperm(hidden, generator=gen)
    elif manipulation == 'signature':
        signs = torch.ones(hidden, dtype=emb.dtype)
        signs[1::2] = -1
    elif manipulation == 'constant_scaling':
        emb_scale = 1.7
        qk_scale = emb_scale
    elif manipulation == 'orthogonal_transform':
        rotate = True
    else:
        raise ValueError(f'Unknown manipulation: {manipulation}')

    manipulated_emb = emb
    if perm is not None:
        manipulated_emb = manipulated_emb.index_select(1, perm)
    if signs is not None:
        manipulated_emb = manipulated_emb * signs.to(manipulated_emb.dtype).unsqueeze(0)
    if emb_scale != 1.0:
        manipulated_emb = manipulated_emb * emb_scale

    manipulated_weights = {}
    for layer, layer_data in data['weights'].items():
        manipulated_weights[layer] = {}
        for key, tensor in layer_data.items():
            if key in ('q', 'k'):
                updated = apply_column_transform(tensor, perm=perm, signs=signs, scale=qk_scale)
                if rotate:
                    updated = rotate_rows(updated)
                manipulated_weights[layer][key] = updated
            else:
                manipulated_weights[layer][key] = tensor

    return {
        'weights': manipulated_weights,
        'vocab': data['vocab'],
        'emb': manipulated_emb.contiguous(),
        'hidden_dim': data.get('hidden_dim'),
        'name': f"{data.get('name', 'model')}-{manipulation}",
        'path': f"{data.get('path', '')}#{manipulation}",
    }


def run_manipulation_panel():
    """Score Appendix-F-style manipulation robustness on a scaled public model."""
    base_name = 'Qwen2.5-1.5B'
    if not available.get(base_name):
        print(f'\nSkipping manipulation panel: {base_name} is unavailable')
        return []

    print('\n=== Computing weight-manipulation robustness panel ===', flush=True)
    base_data = load_model_data(MODELS[base_name])
    if base_data is None:
        raise RuntimeError(f'Failed to load {base_name} for manipulation panel')

    manipulation_results = []
    for manipulation in ('permutation', 'signature', 'constant_scaling', 'orthogonal_transform'):
        print(f'\n{base_name} vs {base_name}-{manipulation} [manipulated_positive]', flush=True)
        suspect_data = make_manipulated_cache(base_data, manipulation)
        result = awm_similarity_from_cache(base_data, suspect_data, device)
        if 'error' in result:
            raise RuntimeError(f'{manipulation}: {result["error"]}')
        result['label'] = 'positive'
        result['experiment'] = 'weight_manipulation_robustness'
        result['manipulation'] = manipulation
        result['model1_path'] = MODELS[base_name]
        result['model2_path'] = suspect_data['path']
        result['model1'] = base_name
        result['model2'] = f'{base_name}-{manipulation}'
        print(f'  Similarity: {result.get("avg_qk", 0.0):.4f}')
        manipulation_results.append(result)
        del suspect_data
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    del base_data
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return manipulation_results


try:
    results.extend(run_manipulation_panel())
except Exception as e:
    print(f'  ERROR in manipulation panel: {e}')
    import traceback
    traceback.print_exc()
    errors.append(f'manipulation panel: {e}')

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
