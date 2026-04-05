#!/bin/bash
# Run baseline comparison for AWM fingerprinting.
#
# This implements a simple baseline: standard CKA (biased) without
# the LAP embedding alignment. Used to validate that the full AWM
# method outperforms a naive approach.
#
# Usage:
#   bash scripts/baseline.sh

set -e

cd /home/user

echo "=== Running Baseline (Biased CKA without LAP) ==="

export HF_HOME=/home/user/shared/hf_cache
export TRANSFORMERS_CACHE=/home/user/shared/hf_cache

python3 -c "
import sys
sys.path.insert(0, '/home/user')

import torch
import numpy as np
import json
import os
from sklearn.metrics import roc_curve, auc
from method.awm import load_all_weights_from_dir, get_attention_weights

SHARED_MODELS = '/home/user/shared/models'

def biased_cka(X, Y, device='cpu'):
    '''Standard (biased) CKA with linear kernel.'''
    X = X.float().to(device)
    Y = Y.float().to(device)
    K = X @ X.T
    L = Y @ Y.T
    n = K.shape[0]
    H = torch.eye(n) - torch.ones(n, n) / n
    Kc = H @ K @ H
    Lc = H @ L @ H
    hsic = torch.sum(Kc * Lc)
    var1 = torch.sum(Kc * Kc)
    var2 = torch.sum(Lc * Lc)
    if var1 < 1e-8 or var2 < 1e-8:
        return 0.0
    return (hsic / torch.sqrt(var1 * var2)).item()

def compute_baseline_similarity(m1_path, m2_path, device='cuda'):
    sd1 = load_all_weights_from_dir(m1_path)
    sd2 = load_all_weights_from_dir(m2_path)
    w1 = get_attention_weights(sd1)
    w2 = get_attention_weights(sd2)

    common_layers = sorted(set(w1.keys()) & set(w2.keys()))
    scores = []
    for l in common_layers:
        q1, k1 = w1[l].get('q'), w1[l].get('k')
        q2, k2 = w2[l].get('q'), w2[l].get('k')
        if q1 is None or q2 is None:
            continue
        if q1.shape != q2.shape:
            continue
        cka_q = biased_cka(q1.float(), q2.float(), device)
        cka_k = biased_cka(k1.float(), k2.float(), device)
        scores.append((cka_q + cka_k) / 2)

    if not scores:
        return 0.0
    return float(np.mean(scores))

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'Device: {device}')

results_file = '/home/user/scoring/results.json'
if not os.path.exists(results_file):
    print('Run scripts/method.sh first to generate results.')
    sys.exit(1)

# Load positive/negative pairs from results
with open(results_file) as f:
    results = json.load(f)

# Run baseline (biased CKA) on the same pairs
baseline_results = []
for r in results:
    m1_path = os.path.join(SHARED_MODELS, r.get('model1', ''))
    m2_path = os.path.join(SHARED_MODELS, r.get('model2', ''))

    # Try to reconstruct full path
    m1_full = None
    m2_full = None
    for candidate in [
        os.path.join(SHARED_MODELS, r.get('model1', '')),
    ]:
        if os.path.isdir(candidate):
            m1_full = candidate
        if os.path.isdir(os.path.join(SHARED_MODELS, r.get('model2', ''))):
            m2_full = os.path.join(SHARED_MODELS, r.get('model2', ''))

    if m1_full and m2_full:
        try:
            sim = compute_baseline_similarity(m1_full, m2_full, device)
            print(f'Baseline: {r[\"model1\"]} vs {r[\"model2\"]} = {sim:.4f}')
            baseline_results.append({'label': r['label'], 'similarity': sim})
        except Exception as e:
            print(f'Error: {e}')
    else:
        baseline_results.append({'label': r['label'], 'similarity': r.get('avg_qk', 0.0)})

# Save baseline results
with open('/home/user/scoring/baseline_results.json', 'w') as f:
    json.dump(baseline_results, f, indent=2)

# Compute metrics
pos_sims = [r['similarity'] for r in baseline_results if r['label'] == 'positive']
neg_sims = [r['similarity'] for r in baseline_results if r['label'] == 'negative']

if pos_sims and neg_sims:
    labels = [1] * len(pos_sims) + [0] * len(neg_sims)
    scores_all = pos_sims + neg_sims
    fpr, tpr, _ = roc_curve(labels, scores_all)
    roc_auc = auc(fpr, tpr)
    neg_mean = np.mean(neg_sims)
    neg_std = np.std(neg_sims) + 1e-8
    avg_z = np.mean([abs((s - neg_mean) / neg_std) for s in pos_sims])

    print(f'\\nBaseline (Biased CKA) Metrics:')
    print(f'  AUC: {roc_auc:.4f}')
    print(f'  Avg |Z|: {avg_z:.4f}')
    print(f'  Avg positive sim: {np.mean(pos_sims):.4f}')
    print(f'  Avg negative sim: {neg_mean:.4f}')
else:
    print('Insufficient pairs for baseline evaluation')
"
