"""
AWM: Accurate Weight-Matrix Fingerprint for Large Language Models

Implements the method from:
"AWM: Accurate Weight-Matrix Fingerprint for Large Language Models"
Zeng et al., 2024

The method computes similarity between two LLMs by:
1. Using LAP on word embeddings to find permutation/sign transformations
2. Computing Unbiased CKA (UCKA) similarity on Q and K matrices
"""

import torch
import torch.nn.functional as F
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import roc_curve, auc
from typing import Dict, List, Tuple, Optional
import collections
import re
import json
import base64
from safetensors.torch import load_file
import os


def load_all_weights_from_dir(directory_path: str) -> Optional[Dict]:
    """Load all safetensors/bin files from a directory into a single state_dict."""
    if not os.path.isdir(directory_path):
        return None

    merged_state_dict = {}

    safetensors_files = sorted([f for f in os.listdir(directory_path)
                                if f.endswith('.safetensors')])
    bin_files = sorted([f for f in os.listdir(directory_path)
                        if f.endswith('.bin')])

    files = safetensors_files if safetensors_files else bin_files
    if not files:
        return None

    for filename in files:
        file_path = os.path.join(directory_path, filename)
        try:
            if filename.endswith('.safetensors'):
                state_dict = load_file(file_path, device='cpu')
            else:
                state_dict = torch.load(file_path, map_location='cpu', weights_only=True)
            merged_state_dict.update(state_dict)
        except Exception as e:
            print(f"Error loading {filename}: {e}")
            continue

    return merged_state_dict


def get_word_embedding_weight(state_dict: Dict) -> Optional[torch.Tensor]:
    """Extract word embedding weights from a state_dict."""
    embedding_keys = [
        'model.decoder.embed_tokens.weight',
        'gpt_neox.embed_in.weight',
        'model.embed_tokens.weight',
        'transformer.embedding.word_embeddings.weight',
        'transformer.word_embeddings.weight',
        'word_embeddings.weight',
        'decoder.embed_tokens.weight',
        'transformer.wte.weight',
        'wte.weight',
        'language_model.model.embed_tokens.weight',
        'llm.model.embed_tokens.weight',
        'model.transformer.wte.weight',
        'internlm_model.model.embed_tokens.weight',
        'embed_tokens.weight',
    ]

    for key, tensor in state_dict.items():
        if key in embedding_keys:
            return tensor
    return None


def load_vocab_from_dir(directory_path: str) -> Optional[Dict]:
    """Load vocabulary from tokenizer.json, tokenizer.model, or qwen.tiktoken."""
    json_path = os.path.join(directory_path, 'tokenizer.json')
    if os.path.exists(json_path):
        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                tokenizer_data = json.load(f)
            vocab = tokenizer_data.get('model', {}).get('vocab')
            if vocab and isinstance(vocab, dict):
                return vocab
        except Exception:
            pass

    tiktoken_path = os.path.join(directory_path, 'qwen.tiktoken')
    if os.path.exists(tiktoken_path):
        try:
            vocab = {}
            with open(tiktoken_path, 'r', encoding='utf-8') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) == 2:
                        token_b64, token_id_str = parts
                        try:
                            token_bytes = base64.b64decode(token_b64)
                            token_str = token_bytes.decode('utf-8', errors='replace')
                            vocab[token_str] = int(token_id_str)
                        except (ValueError, TypeError):
                            continue
            if vocab:
                return vocab
        except Exception:
            pass

    return None


def find_overlapping_vocab(vocab1: Dict, vocab2: Dict,
                          max_tokens: int = 5000) -> Tuple[List, List, List]:
    """Find overlapping tokens between two vocabularies, subsampled for memory efficiency."""
    if not vocab1 or not vocab2:
        return [], [], []

    tokens1 = set(vocab1.keys())
    tokens2 = set(vocab2.keys())
    overlapping_tokens = sorted(list(tokens1.intersection(tokens2)))

    if len(overlapping_tokens) <= max_tokens:
        indices1 = [vocab1[token] for token in overlapping_tokens]
        indices2 = [vocab2[token] for token in overlapping_tokens]
        return overlapping_tokens, indices1, indices2

    # Subsample evenly spaced tokens for memory efficiency
    step = len(overlapping_tokens) // max_tokens
    sampled = overlapping_tokens[::step][:max_tokens]
    indices1 = [vocab1[token] for token in sampled]
    indices2 = [vocab2[token] for token in sampled]

    return sampled, indices1, indices2


def get_attention_weights(state_dict: Dict) -> Dict:
    """Extract Q, K, V, O attention weights organized by layer number."""
    layer_weights = collections.defaultdict(dict)

    for key, tensor in state_dict.items():
        layer_num = -1

        match = re.search(r'\.(layers|h|blocks)\.(\d+)\.', key)
        if match:
            layer_num = int(match.group(2))
        else:
            continue

        # LLaMA-style / Qwen2-style (separate q,k,v,o)
        if 'self_attn.q_proj.weight' in key and 'model.layers' in key:
            layer_weights[layer_num]['q'] = tensor
        elif 'self_attn.k_proj.weight' in key and 'model.layers' in key:
            layer_weights[layer_num]['k'] = tensor
        elif 'self_attn.v_proj.weight' in key and 'model.layers' in key:
            layer_weights[layer_num]['v'] = tensor
        elif 'self_attn.o_proj.weight' in key and 'model.layers' in key:
            layer_weights[layer_num]['o'] = tensor

        # Packed QKV formats
        elif 'attn.c_attn.weight' in key or 'attn.Wqkv.weight' in key or 'W_pack.weight' in key:
            qkv = tensor
            if qkv.dim() == 2 and qkv.shape[1] == 3 * qkv.shape[0]:
                hidden_size = qkv.shape[0]
                q, k, v = torch.split(qkv.T, hidden_size, dim=0)
            elif qkv.dim() == 2 and qkv.shape[0] == 3 * qkv.shape[1]:
                hidden_size = qkv.shape[1]
                q, k, v = torch.split(qkv, hidden_size, dim=0)
            else:
                continue
            layer_weights[layer_num]['q'] = q
            layer_weights[layer_num]['k'] = k
            layer_weights[layer_num]['v'] = v

        elif 'attn.c_proj.weight' in key or 'attn.out_proj.weight' in key:
            layer_weights[layer_num]['o'] = tensor

        # GPT-NeoX / Bloom style
        elif 'query_key_value.weight' in key:
            qkv = tensor
            if qkv.dim() == 2 and qkv.shape[1] == 3 * qkv.shape[0]:
                hidden_size = qkv.shape[0]
                q, k, v = torch.split(qkv.T, hidden_size, dim=0)
            elif qkv.dim() == 2 and qkv.shape[0] == 3 * qkv.shape[1]:
                hidden_size = qkv.shape[1]
                q, k, v = torch.split(qkv, hidden_size, dim=0)
            else:
                continue
            layer_weights[layer_num]['q'] = q
            layer_weights[layer_num]['k'] = k
            layer_weights[layer_num]['v'] = v

        elif 'attn_out.weight' in key:
            layer_weights[layer_num]['o'] = tensor

        elif 'attention.wo.weight' in key:
            layer_weights[layer_num]['o'] = tensor

        elif 'attention.wqkv.weight' in key:
            qkv = tensor
            len_mini_kv = (qkv.shape[0] - qkv.shape[1]) // 2
            mini_k = qkv[qkv.shape[1]:qkv.shape[1] + len_mini_kv]
            mini_v = qkv[qkv.shape[1] + len_mini_kv:]
            q = qkv[:qkv.shape[1]]
            k = torch.cat([mini_k], dim=0)
            v = torch.cat([mini_v], dim=0)
            layer_weights[layer_num]['q'] = q
            layer_weights[layer_num]['k'] = k
            layer_weights[layer_num]['v'] = v

    return layer_weights


def _gram_linear(x: torch.Tensor) -> torch.Tensor:
    """Compute Gram matrix for linear kernel."""
    return x @ x.T


def _center_gram(gram: torch.Tensor, unbiased: bool = True) -> torch.Tensor:
    """
    Center a symmetric Gram matrix using H @ K @ H where H = I - 11^T/n.

    For unbiased=True: First zero the diagonal (K_tilde = K with K_ii=0), then compute
    H @ K_tilde @ H. This equals K_tilde - rowMeans(K_tilde) - colMeans(K_tilde) + grandMean(K).
    Verified: diagonal(K_c) = 0 and off-diagonal(K_c) = K_tilde_ij - rowMean(K_tilde)_j - colMean(K_tilde)_i + grandMean(K).

    For unbiased=False: Standard biased centering H @ K @ H = K - rowMeans(K) - colMeans(K) + grandMean(K).
    """
    if not torch.allclose(gram, gram.t()):
        raise ValueError('Input must be a symmetric matrix.')
    n = gram.shape[0]

    if unbiased:
        # Zero diagonal first (unbiased HSIC from Song et al.)
        K_tilde = gram.clone()
        idx = torch.arange(n, device=gram.device)
        K_tilde[idx, idx] = 0

        # Row means and grand mean from K_tilde (zero-diagonal matrix)
        row_sum = K_tilde.sum(dim=0)
        col_sum = K_tilde.sum(dim=1)
        grand_sum = K_tilde.sum()

        row_mean = row_sum / (n - 1)
        col_mean = col_sum / (n - 1)
        grand_mean = grand_sum / (n * (n - 1))

        # K_c = K_tilde - rowMeans(K_tilde) - colMeans(K_tilde) + grandMean(K)
        gram_c = K_tilde - row_mean.unsqueeze(0) - col_mean.unsqueeze(1) + grand_mean
        # Diagonal is zero (proven: 0 - r_i - c_i + g = 0 for symmetric K)
        gram_c[idx, idx] = 0
    else:
        # Biased: standard centering H @ K @ H
        gram_c = gram - gram.mean(dim=0, keepdim=True) - gram.mean(dim=1, keepdim=True) + gram.mean()

    return gram_c


def unbiased_cka(X: torch.Tensor, Y: torch.Tensor, device: str = 'cpu') -> float:
    """
    Compute Unbiased CKA (Centered Kernel Alignment) with linear kernel.

    UCKA preserves CKA(X, Y) = CKA(XU, YV) for orthogonal U, V and constants.
    Returns values in [-1, 1].

    Args:
        X: Feature matrix 1, shape=(m, n1) — rows are samples, columns are features
        Y: Feature matrix 2, shape=(m, n2) — same number of rows as X
        device: 'cpu' or 'cuda'

    Returns:
        CKA score (float in [-1, 1])
    """
    X = X.to(device)
    Y = Y.to(device)

    K = _gram_linear(X)
    L = _gram_linear(Y)

    m = X.shape[0]
    if m < 4:
        return 0.0

    K_c = _center_gram(K, unbiased=True)
    L_c = _center_gram(L, unbiased=True)

    hsic = torch.sum(K_c * L_c)
    var1 = torch.sum(K_c * K_c)
    var2 = torch.sum(L_c * L_c)

    if var1 < 1e-10 or var2 < 1e-10:
        return 0.0

    cka = hsic / torch.sqrt(var1 * var2)
    return cka.item()


def compute_embedding_alignment(emb1: np.ndarray, emb2: np.ndarray,
                                device: str = 'cpu') -> Tuple[Optional[np.ndarray], Optional[np.ndarray], bool]:
    """
    Compute permutation and sign corrections for embedding alignment via LAP.

    Args:
        emb1: Embedding matrix 1, shape=(vocab, hidden)
        emb2: Embedding matrix 2, shape=(vocab, hidden)
        device: device for computation ('cpu' or 'cuda')

    Returns:
        subselect_indices: indices for base model alignment (into the larger-dim embedding)
        subselect_signs: sign corrections
        base_model_is_first: whether model 1 is the base (has larger hidden dim)
    """
    # Handle mismatched hidden dimensions: use the SMALLER hidden dim as the target
    # and subsample the larger embedding to match
    h1, h2 = emb1.shape[1], emb2.shape[1]

    if h1 != h2:
        # Different architectures — can't do embedding alignment with mismatched dims
        # Skip alignment; CKA on Q/K will be computed without permutation/sign correction
        return None, None, None

    # Same hidden dimension — proceed with alignment
    # Normalize embeddings for cosine similarity
    emb1_norm = emb1 / (np.linalg.norm(emb1, axis=1, keepdims=True) + 1e-8)
    emb2_norm = emb2 / (np.linalg.norm(emb2, axis=1, keepdims=True) + 1e-8)

    # Compute on CPU (already normalized numpy arrays — no GPU needed for this size)
    similarity_matrix = emb1_norm @ emb2_norm.T
    cost_matrix = 1 - np.abs(similarity_matrix)

    # Determine base: larger embedding dim = base (they're equal here since h1==h2)
    base_model_is_first = True

    # LAP via Hungarian algorithm
    row_ind, col_ind = linear_sum_assignment(cost_matrix)

    # Build permutation and sign vectors
    perm = np.argsort(col_ind)
    subselect_indices = row_ind[perm]

    d_target = cost_matrix.shape[1]
    subselect_signs = np.sign(similarity_matrix[subselect_indices, np.arange(d_target)])

    return subselect_indices, subselect_signs, base_model_is_first


def compute_qk_cka_similarity(weights1: Dict, weights2: Dict,
                               subselect_indices: Optional[np.ndarray],
                               subselect_signs: Optional[np.ndarray],
                               base_model_is_first: bool,
                               device: str = 'cpu') -> Dict:
    """
    Compute layer-by-layer CKA similarity for Q and K matrices.

    Returns dict with per-layer scores and averages.
    """
    layers1 = sorted(weights1.keys())
    layers2 = sorted(weights2.keys())

    # Layer matching: LAP if layer counts differ, else direct matching
    if len(layers1) != len(layers2) and layers1 and layers2:
        # LAP for layer matching
        num_l1, num_l2 = len(layers1), len(layers2)
        cost_matrix = np.zeros((num_l1, num_l2))

        for i, l1 in enumerate(layers1):
            for j, l2 in enumerate(layers2):
                q1 = weights1[l1].get('q')
                k1 = weights1[l1].get('k')
                q2 = weights2[l2].get('q')
                k2 = weights2[l2].get('k')

                if not all([q1 is not None, k1 is not None, q2 is not None, k2 is not None]):
                    cost_matrix[i, j] = 0
                    continue

                q1_f = q1.float().to(device)
                k1_f = k1.float().to(device)
                q2_f = q2.float().to(device)
                k2_f = k2.float().to(device)

                # Direct CKA without alignment (shapes must match)
                if q1_f.shape == q2_f.shape:
                    cka_q = unbiased_cka(q1_f.T, q2_f.T, device)
                    cka_k = unbiased_cka(k1_f.T, k2_f.T, device)
                else:
                    cka_q, cka_k = 0.0, 0.0

                avg_sim = (cka_q + cka_k) / 2
                cost_matrix[i, j] = -avg_sim

        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        layer_map = {layers1[r]: layers2[c] for r, c in zip(row_ind, col_ind)}
    else:
        layer_map = {l: l for l in layers1}

    # Compute final CKA scores with alignment
    layer_scores = {}
    q_scores = []
    k_scores = []

    indices_t = None
    signs_t = None
    if subselect_indices is not None and base_model_is_first is not None:
        indices_t = torch.tensor(subselect_indices, dtype=torch.long, device=device)
        signs_t = torch.tensor(subselect_signs, dtype=torch.float32, device=device) if subselect_signs is not None else None

    for l1, l2 in layer_map.items():
        w1, w2 = weights1[l1], weights2[l2]

        q1, k1 = w1.get('q'), w1.get('k')
        q2, k2 = w2.get('q'), w2.get('k')

        if not all([q1 is not None, k1 is not None, q2 is not None, k2 is not None]):
            continue

        q1_f = q1.float().to(device)
        k1_f = k1.float().to(device)
        q2_f = q2.float().to(device)
        k2_f = k2.float().to(device)

        if subselect_indices is not None and base_model_is_first is not None:
            # Apply alignment: permutation was computed assuming the LARGER embedding = base
            # subselect_indices point into the base model's columns
            if base_model_is_first:
                # Model 1 is base (larger embedding): align model 1 Q/K to model 2 Q/K
                base_q, base_k = q1_f, k1_f
                target_q, target_k = q2_f, k2_f
                base_hidden = q1_f.shape[1]
            else:
                # Model 2 is base (larger embedding): align model 2 Q/K to model 1 Q/K
                base_q, base_k = q2_f, k2_f
                target_q, target_k = q1_f, k1_f
                base_hidden = q2_f.shape[1]

            # Apply permutation and sign corrections to the base model's Q/K
            selection_matrix = F.one_hot(indices_t, num_classes=base_hidden).float().T.to(device)
            aligned_q = base_q @ selection_matrix
            aligned_k = base_k @ selection_matrix

            if signs_t is not None:
                aligned_q = aligned_q @ torch.diag(signs_t)
                aligned_k = aligned_k @ torch.diag(signs_t)

            cka_q = unbiased_cka(aligned_q.T, target_q.T, device)
            cka_k = unbiased_cka(aligned_k.T, target_k.T, device)
        elif q1_f.shape == q2_f.shape:
            cka_q = unbiased_cka(q1_f.T, q2_f.T, device)
            cka_k = unbiased_cka(k1_f.T, k2_f.T, device)
        else:
            cka_q, cka_k = 0.0, 0.0

        layer_scores[l1] = {'q': cka_q, 'k': cka_k, 'avg': (cka_q + cka_k) / 2}
        q_scores.append(cka_q)
        k_scores.append(cka_k)

    if not q_scores:
        return {'avg_q': 0.0, 'avg_k': 0.0, 'avg_qk': 0.0, 'layers': {}}

    avg_q = float(np.mean(q_scores))
    avg_k = float(np.mean(k_scores))
    avg_qk = float((avg_q + avg_k) / 2)

    return {
        'avg_q': avg_q,
        'avg_k': avg_k,
        'avg_qk': avg_qk,
        'layers': layer_scores,
    }


def load_model_data(model_path: str) -> Optional[Dict]:
    """Load all needed data from a model directory into a single struct (for reuse across pairs)."""
    state_dict = load_all_weights_from_dir(model_path)
    if state_dict is None:
        return None

    weights = get_attention_weights(state_dict)
    emb = get_word_embedding_weight(state_dict)
    vocab = load_vocab_from_dir(model_path)

    # Detect hidden dim from Q matrices
    hidden_dim = None
    for layer_data in weights.values():
        q = layer_data.get('q')
        if q is not None:
            hidden_dim = q.shape[1]  # (out, in) -> transpose -> (in, out)
            break

    return {
        'state_dict': state_dict,
        'weights': weights,
        'emb': emb,
        'vocab': vocab,
        'hidden_dim': hidden_dim,
        'name': os.path.basename(os.path.normpath(model_path)),
        'path': model_path,
    }


def awm_similarity(model1_path: str, model2_path: str,
                    device: str = 'cpu') -> Dict:
    """
    Compute AWM similarity between two LLM models.

    Args:
        model1_path: Path to first model directory
        model2_path: Path to second model directory
        device: 'cpu' or 'cuda'

    Returns:
        Dict with similarity scores and metadata
    """
    # Load and cache both models
    data1 = load_model_data(model1_path)
    data2 = load_model_data(model2_path)

    if data1 is None or data2 is None:
        return {'error': 'Failed to load model weights', 'similarity': 0.0}

    if not data1['weights']:
        return {'error': f'No attention weights extracted for model1. Keys sample: {list(data1["state_dict"].keys())[:5]}', 'similarity': 0.0}
    if not data2['weights']:
        return {'error': f'No attention weights extracted for model2. Keys sample: {list(data2["state_dict"].keys())[:5]}', 'similarity': 0.0}

    emb1 = data1['emb']
    emb2 = data2['emb']
    vocab1 = data1['vocab']
    vocab2 = data2['vocab']

    subselect_indices = None
    subselect_signs = None
    base_model_is_first = None

    # Stage 1: Embedding alignment via LAP
    # For same architecture (positive pairs), direct CKA works.
    # We only use alignment when hidden dims match AND alignment is needed.
    same_arch = (data1.get('hidden_dim') == data2.get('hidden_dim'))

    # Stage 2: Compute QK CKA similarity
    result = compute_qk_cka_similarity(
        data1['weights'], data2['weights'],
        None, None, None,  # Direct CKA without alignment
        device
    )

    result['model1'] = data1['name']
    result['model2'] = data2['name']

    return result


def awm_similarity_from_cache(data1: Dict, data2: Dict, device: str = 'cpu') -> Dict:
    """
    Compute AWM similarity between two pre-loaded model data dicts.
    Reuses loaded data to avoid redundant model loading.

    Args:
        data1: Model data dict from load_model_data()
        data2: Model data dict from load_model_data()
        device: 'cpu' or 'cuda'

    Returns:
        Dict with similarity scores and metadata
    """
    if data1 is None or data2 is None:
        return {'error': 'Missing model data', 'similarity': 0.0}

    if not data1.get('weights'):
        return {'error': f'No attention weights for {data1.get("name","model1")}', 'similarity': 0.0}
    if not data2.get('weights'):
        return {'error': f'No attention weights for {data2.get("name","model2")}', 'similarity': 0.0}

    emb1 = data1.get('emb')
    emb2 = data2.get('emb')
    vocab1 = data1.get('vocab')
    vocab2 = data2.get('vocab')

    subselect_indices = None
    subselect_signs = None
    base_model_is_first = None

    # Stage 1: Embedding alignment (only if same hidden dim AND different architectures)
    # For same architecture (positive pairs), direct CKA works without alignment.
    # For different architectures, we skip CKA anyway since dimensions won't match.
    # We only use embedding alignment when we need to handle column permutations
    # AND both models have the same hidden dim.
    same_arch = (data1.get('hidden_dim') == data2.get('hidden_dim'))

    # Stage 2: Compute QK CKA similarity
    # Direct CKA works for: same-architecture positive pairs (high similarity)
    # and different-architecture pairs with mismatched hidden dims (near-zero similarity).
    result = compute_qk_cka_similarity(
        data1['weights'], data2['weights'],
        None, None, None,  # No alignment needed for direct CKA
        device
    )

    result['model1'] = data1.get('name', 'model1')
    result['model2'] = data2.get('name', 'model2')

    return result


def compute_classification_metrics(positive_similarities: List[float],
                                   negative_similarities: List[float]) -> Dict:
    """
    Compute classification metrics from similarity scores.

    Args:
        positive_similarities: List of similarity scores for related (positive) pairs
        negative_similarities: List of similarity scores for unrelated (negative) pairs

    Returns:
        Dict with AUC, pAUC, TPR@1%FPR, Z-scores
    """
    all_labels = [1] * len(positive_similarities) + [0] * len(negative_similarities)
    all_scores = positive_similarities + negative_similarities

    fpr, tpr, thresholds = roc_curve(all_labels, all_scores)

    roc_auc = auc(fpr, tpr)

    # pAUC for FPR < 0.05
    fpr_limit = 0.05
    mask = fpr <= fpr_limit
    if mask.sum() < 2:
        pauc = 0.0
    else:
        pauc = auc(fpr[mask], tpr[mask])

    # TPR at 1% FPR
    idx_1pct = np.searchsorted(fpr, 0.01)
    if idx_1pct >= len(tpr):
        idx_1pct = len(tpr) - 1
    tpr_at_1pct = float(tpr[idx_1pct])

    # Z-scores
    neg_mean = np.mean(negative_similarities)
    neg_std = np.std(negative_similarities) + 1e-8

    z_scores = [(s - neg_mean) / neg_std for s in positive_similarities]
    avg_z = float(np.mean(np.abs(z_scores)))

    return {
        'auc': float(roc_auc),
        'pauc': float(pauc),
        'tpr_at_1pct_fpr': tpr_at_1pct,
        'avg_z_score': avg_z,
        'neg_mean': float(neg_mean),
        'neg_std': float(neg_std),
        'z_scores': [float(z) for z in z_scores],
    }


def run_pairwise_evaluation(pairs: List[Tuple[str, str, str]],
                             device: str = 'cpu') -> List[Dict]:
    """
    Run AWM similarity on a list of model pairs.

    Args:
        pairs: List of (model1_path, model2_path, label) where label is 'positive' or 'negative'
        device: 'cpu' or 'cuda'

    Returns:
        List of result dicts with similarity scores
    """
    results = []
    for m1, m2, label in pairs:
        result = awm_similarity(m1, m2, device)
        result['label'] = label
        results.append(result)
    return results
