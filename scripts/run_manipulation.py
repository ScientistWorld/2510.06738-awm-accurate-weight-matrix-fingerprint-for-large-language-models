#!/usr/bin/env python3
"""Run AWM on explicit weight manipulations from the paper's robustness claim."""

import argparse
import copy
import gc
import json
import os
import sys
from typing import Dict

import torch

sys.path.insert(0, '/home/user')

from method.awm import awm_similarity_from_cache, load_model_data


BASE_MODEL = '/home/user/data/downloads/Qwen2.5-1.5B'
RESULTS_PATH = '/home/user/scoring/results.json'
THRESHOLD = 0.95


def clone_qk_weights(weights: Dict) -> Dict:
    """Clone the Q/K-only layer dictionary used by AWM."""
    cloned = {}
    for layer, layer_weights in weights.items():
        cloned[layer] = {}
        for name in ('q', 'k'):
            tensor = layer_weights.get(name)
            if tensor is not None:
                cloned[layer][name] = tensor.clone()
    return cloned


def package_manipulated(base_data: Dict, name: str, emb: torch.Tensor, weights: Dict) -> Dict:
    return {
        'weights': weights,
        'vocab': base_data['vocab'],
        'emb': emb,
        'hidden_dim': base_data.get('hidden_dim'),
        'name': name,
        'path': f'in_memory::{name}',
    }


def hidden_transform(base_data: Dict, name: str, permutation: torch.Tensor,
                     signs: torch.Tensor, scale: float) -> Dict:
    """Apply W_emb -> scale * W_emb P D and W_q/k -> scale^-1 * W_q/k P D."""
    emb = base_data['emb']
    dtype = emb.dtype
    sign_emb = signs.to(dtype=dtype).unsqueeze(0)
    emb_new = emb.index_select(1, permutation) * sign_emb * scale

    weights = {}
    for layer, layer_weights in base_data['weights'].items():
        weights[layer] = {}
        for key in ('q', 'k'):
            tensor = layer_weights.get(key)
            if tensor is None:
                continue
            sign_w = signs.to(dtype=tensor.dtype).unsqueeze(0)
            weights[layer][key] = tensor.index_select(1, permutation) * sign_w / scale

    return package_manipulated(base_data, name, emb_new, weights)


def random_orthogonal(n: int, seed: int, device: str) -> torch.Tensor:
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    matrix = torch.randn((n, n), generator=generator, device=device)
    q, r = torch.linalg.qr(matrix)
    # Make the sign convention deterministic.
    signs = torch.sign(torch.diagonal(r))
    signs[signs == 0] = 1
    return q * signs.unsqueeze(0)


def orthogonal_output_transform(base_data: Dict, device: str) -> Dict:
    """Apply W_q/k -> U W_q/k with per-matrix orthogonal U."""
    weights = {}
    for layer, layer_weights in base_data['weights'].items():
        weights[layer] = {}
        for offset, key in enumerate(('q', 'k')):
            tensor = layer_weights.get(key)
            if tensor is None:
                continue
            tensor_device = tensor.float().to(device)
            u = random_orthogonal(tensor_device.shape[0], seed=10_000 + layer * 7 + offset, device=device)
            transformed = (u @ tensor_device).cpu().to(dtype=tensor.dtype)
            weights[layer][key] = transformed
            del tensor_device, u
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    return package_manipulated(
        base_data,
        'qwen2.5-1.5b_orthogonal_output_transform',
        base_data['emb'].clone(),
        weights,
    )


def build_manipulations(base_data: Dict, device: str):
    hidden = base_data['hidden_dim']
    if hidden is None:
        raise RuntimeError('Could not infer hidden dimension for base model')

    generator = torch.Generator()
    generator.manual_seed(20260415)
    permutation = torch.randperm(hidden, generator=generator)
    signs = torch.where(
        torch.rand(hidden, generator=generator) >= 0.5,
        torch.ones(hidden),
        -torch.ones(hidden),
    )
    identity = torch.arange(hidden)
    ones = torch.ones(hidden)

    return [
        ('permutation', hidden_transform(base_data, 'qwen2.5-1.5b_permutation', permutation, ones, 1.0)),
        ('signature', hidden_transform(base_data, 'qwen2.5-1.5b_signature', identity, signs, 1.0)),
        ('constant_scaling', hidden_transform(base_data, 'qwen2.5-1.5b_constant_scaling', identity, ones, 3.0)),
        ('orthogonal_transform', orthogonal_output_transform(base_data, device)),
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--append', action='store_true', help='Append to existing scoring/results.json')
    parser.add_argument('--output', default=RESULTS_PATH)
    args = parser.parse_args()

    device = os.environ.get('AWM_DEVICE')
    if not device:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    print('=== AWM Weight-Manipulation Robustness ===')
    print(f'Base model: {BASE_MODEL}')
    print(f'Device: {device}')
    print(f'Detection threshold: {THRESHOLD:.2f}')

    base_data = load_model_data(BASE_MODEL)
    if base_data is None:
        raise RuntimeError(f'Failed to load base model: {BASE_MODEL}')

    existing = []
    if args.append and os.path.exists(args.output):
        with open(args.output) as f:
            existing = json.load(f)
        existing = [
            r for r in existing
            if r.get('experiment') != 'weight_manipulation_robustness'
        ]

    manipulation_results = []
    for manipulation, manipulated_data in build_manipulations(base_data, device):
        print(f'\n{manipulation}', flush=True)
        result = awm_similarity_from_cache(base_data, manipulated_data, device)
        if 'error' in result:
            raise RuntimeError(f'{manipulation}: {result["error"]}')
        result['experiment'] = 'weight_manipulation_robustness'
        result['label'] = 'positive'
        result['manipulation'] = manipulation
        result['detection_threshold'] = THRESHOLD
        result['model1'] = base_data.get('name', 'base')
        result['model2'] = manipulated_data.get('name', manipulation)
        result['model1_path'] = BASE_MODEL
        result['model2_path'] = manipulated_data.get('path')
        similarity = float(result.get('avg_qk', 0.0))
        result['detected'] = similarity >= THRESHOLD
        print(f'  Similarity: {similarity * 100:.4f}% detected={result["detected"]}')
        manipulation_results.append(result)
        del manipulated_data
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump(existing + manipulation_results, f, indent=2)

    rate = sum(1 for r in manipulation_results if r['detected']) / len(manipulation_results)
    min_sim = min(float(r.get('avg_qk', 0.0)) for r in manipulation_results)
    print(f'\nDetection rate: {rate:.4f}')
    print(f'Min manipulated similarity: {min_sim * 100:.4f}%')
    print(f'Results written to {args.output}')


if __name__ == '__main__':
    main()
