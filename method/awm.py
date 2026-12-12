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
            if vocab and isinstance(vocab, list):  # Unigram: [[piece, score], ...]
                return {item[0]: i for i, item in enumerate(vocab)}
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

    sentencepiece_path = os.path.join(directory_path, 'tokenizer.model')
    if os.path.exists(sentencepiece_path):
        try:
            import sentencepiece as spm
            processor = spm.SentencePieceProcessor()
            processor.Load(sentencepiece_path)
            return {processor.IdToPiece(i): i for i in range(processor.GetPieceSize())}
        except Exception:
            pass

    return None


def find_overlapping_vocab(vocab1: Dict, vocab2: Dict,
                          max_tokens: Optional[int] = None) -> Tuple[List, List, List]:
    """Find the tokens shared by two vocabularies (Algorithm 1, line 2).

    The paper uses every shared token. ``max_tokens`` optionally subsamples
    evenly spaced shared tokens (Appendix C.1 ablation)."""
    if not vocab1 or not vocab2:
        return [], [], []

    tokens1 = set(vocab1.keys())
    tokens2 = set(vocab2.keys())
    overlapping_tokens = sorted(list(tokens1.intersection(tokens2)))

    if max_tokens is None or max_tokens <= 0 or len(overlapping_tokens) <= max_tokens:
        indices1 = [vocab1[token] for token in overlapping_tokens]
        indices2 = [vocab2[token] for token in overlapping_tokens]
        return overlapping_tokens, indices1, indices2

    # Subsample evenly spaced shared tokens for memory efficiency. The paper's
    # Appendix C.1 reports that AWM remains effective with as few as 100 shared
    # tokens, so this preserves the core algorithm while keeping LAP cheap.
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
    n = gram.shape[0]
    # Fast path for large matrices: assume symmetric (Gram matrices from x @ x.T always are)
    if n < 200:
        if not torch.allclose(gram, gram.t(), atol=1e-6, rtol=1e-3):
            raise ValueError('Input must be a symmetric matrix.')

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


def _unbiased_hsic_from_gram(K: torch.Tensor, L: torch.Tensor) -> torch.Tensor:
    """Song et al. unbiased HSIC estimator used by AWM Eq. (12)."""
    m = K.shape[0]
    idx = torch.arange(m, device=K.device)
    K = K.clone()
    L = L.clone()
    K[idx, idx] = 0.0
    L[idx, idx] = 0.0

    trace_term = (K * L).sum()
    sum_k = K.sum()
    sum_l = L.sum()
    middle_term = (sum_k * sum_l) / ((m - 1) * (m - 2))
    last_term = (2.0 / (m - 2)) * (K @ L).sum()
    return (trace_term + middle_term - last_term) / (m * (m - 3))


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
    m = X.shape[0]
    if m < 4:
        return 0.0

    # Float32 for speed; float32 Gram matrices are always symmetric enough
    X_f = X.to(device).float()
    Y_f = Y.to(device).float()

    K = X_f @ X_f.T
    L = Y_f @ Y_f.T

    hsic = _unbiased_hsic_from_gram(K, L)
    var1 = _unbiased_hsic_from_gram(K, K)
    var2 = _unbiased_hsic_from_gram(L, L)

    if var1 < 1e-10 or var2 < 1e-10:
        return 0.0

    cka = hsic / torch.sqrt(var1 * var2)
    return cka.item()


def compute_embedding_alignment(emb1: torch.Tensor, emb2: torch.Tensor,
                                device: str = 'cpu') -> Tuple[Optional[np.ndarray], Optional[np.ndarray], bool]:
    """
    Compute permutation and sign corrections for embedding alignment via LAP.

    Args:
        emb1: Shared-token embedding matrix 1, shape=(n_shared_tokens, hidden1)
        emb2: Shared-token embedding matrix 2, shape=(n_shared_tokens, hidden2)
        device: device for computation ('cpu' or 'cuda')

    Returns:
        subselect_indices: for each target column in model 2, the matched source
            column in model 1.
        subselect_signs: sign corrections for the matched columns.
        base_model_is_first: always True; Algorithm 1 aligns A to B. Use
            _alignment_from_model_data() for order-invariant model-pair alignment.
    """
    h1, h2 = emb1.shape[1], emb2.shape[1]
    if emb1.shape[0] < 4 or h1 < h2:
        return None, None, True

    # Algorithm 1 builds C over embedding columns, not token rows:
    # C[k,l] = cos(W_A_shared[:,k], W_B_shared[:,l]).
    emb1_t = emb1.float().to(device)
    emb2_t = emb2.float().to(device)
    emb1_t = F.normalize(emb1_t, p=2, dim=0, eps=1e-8)
    emb2_t = F.normalize(emb2_t, p=2, dim=0, eps=1e-8)
    similarity_matrix = (emb1_t.T @ emb2_t).cpu().numpy()
    cost_matrix = -np.abs(similarity_matrix)

    # LAP via Hungarian algorithm, maximizing absolute cosine similarity.
    row_ind, col_ind = linear_sum_assignment(cost_matrix)

    if len(col_ind) != h2:
        return None, None, True

    # Build target-ordered source indices and signature vector:
    # aligned_A[:, j] = A[:, source_for_target[j]] * sign[j].
    order = np.argsort(col_ind)
    subselect_indices = row_ind[order].astype(np.int64)
    target_cols = col_ind[order]
    subselect_signs = np.sign(similarity_matrix[subselect_indices, target_cols]).astype(np.float32)
    subselect_signs[subselect_signs == 0] = 1.0

    return subselect_indices, subselect_signs, True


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

    indices_t = None
    signs_t = None
    if subselect_indices is not None and base_model_is_first is not None:
        indices_t = torch.tensor(subselect_indices, dtype=torch.long, device=device)
        signs_t = torch.tensor(subselect_signs, dtype=torch.float32, device=device) if subselect_signs is not None else None

    # Move every layer's Q/K to the compute device once (float32).
    dev1 = {l: {n: t.float().to(device) for n, t in weights1[l].items() if n in ('q', 'k')} for l in layers1}
    dev2 = {l: {n: t.float().to(device) for n, t in weights2[l].items() if n in ('q', 'k')} for l in layers2}

    def score_layer_pair(l1: int, l2: int) -> Optional[Tuple[float, float]]:
        w1, w2 = dev1[l1], dev2[l2]

        q1_f, k1_f = w1.get('q'), w1.get('k')
        q2_f, k2_f = w2.get('q'), w2.get('k')

        if not all([q1_f is not None, k1_f is not None, q2_f is not None, k2_f is not None]):
            return None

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
            aligned_q = base_q.index_select(1, indices_t)
            aligned_k = base_k.index_select(1, indices_t)

            if signs_t is not None:
                aligned_q = aligned_q * signs_t.unsqueeze(0)
                aligned_k = aligned_k * signs_t.unsqueeze(0)

            cka_q = unbiased_cka(aligned_q.T, target_q.T, device)
            cka_k = unbiased_cka(aligned_k.T, target_k.T, device)
        elif q1_f.shape == q2_f.shape:
            cka_q = unbiased_cka(q1_f.T, q2_f.T, device)
            cka_k = unbiased_cka(k1_f.T, k2_f.T, device)
        else:
            return None

        return cka_q, cka_k

    # For equal depth, Algorithm 1 compares corresponding layer indices. For
    # structural discrepancies such as pruning, Appendix E assigns layers by
    # maximizing pairwise Q/K UCKA similarity across all source/target layers.
    if len(layers1) != len(layers2) and layers1 and layers2:
        pair_scores = {}
        score_matrix = np.full((len(layers1), len(layers2)), -1e6, dtype=np.float64)
        for i, l1 in enumerate(layers1):
            for j, l2 in enumerate(layers2):
                scored = score_layer_pair(l1, l2)
                if scored is None:
                    continue
                cka_q, cka_k = scored
                score = (abs(cka_q) + abs(cka_k)) / 2
                pair_scores[(l1, l2)] = (cka_q, cka_k)
                score_matrix[i, j] = score

        row_ind, col_ind = linear_sum_assignment(-score_matrix)
        layer_pairs = []
        for i, j in zip(row_ind, col_ind):
            if score_matrix[i, j] <= -1e5:
                continue
            layer_pairs.append((layers1[i], layers2[j], pair_scores[(layers1[i], layers2[j])]))
    else:
        layer_pairs = []
        common_layers = [l for l in layers1 if l in weights2]
        for l in common_layers:
            scored = score_layer_pair(l, l)
            if scored is not None:
                layer_pairs.append((l, l, scored))

    # Compute final CKA scores with alignment
    layer_scores = {}
    q_scores = []
    k_scores = []

    for l1, l2, (cka_q, cka_k) in layer_pairs:

        # Algorithm 1 aggregates |s_Q| and |s_K|. UCKA can be negative, so
        # signed averaging would incorrectly allow layer scores to cancel.
        abs_q = abs(cka_q)
        abs_k = abs(cka_k)
        layer_scores[str(l1)] = {
            'matched_layer': int(l2),
            'q': cka_q,
            'k': cka_k,
            'avg': (abs_q + abs_k) / 2,
        }
        q_scores.append(abs_q)
        k_scores.append(abs_k)

    if not q_scores:
        return {'error': 'No comparable Q/K layer pairs after embedding alignment', 'avg_q': 0.0, 'avg_k': 0.0, 'avg_qk': 0.0, 'layers': {}}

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
    """Load only needed data from a model directory into a struct for reuse.

    Only loads Q/K weights and vocabulary — does NOT keep full state_dict
    to minimize memory usage.
    """
    state_dict = load_all_weights_from_dir(model_path)
    if state_dict is None:
        return None

    # Extract only what we need: Q/K weights
    weights = get_attention_weights(state_dict)
    vocab = load_vocab_from_dir(model_path)
    emb = get_word_embedding_weight(state_dict)

    # Detect hidden dim from Q matrices
    hidden_dim = None
    for layer_data in weights.values():
        q = layer_data.get('q')
        if q is not None:
            hidden_dim = q.shape[1]
            break

    # Drop state_dict to free memory — keep only Q/K weights + vocab
    del state_dict

    return {
        'weights': weights,
        'vocab': vocab,
        'emb': emb,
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
        return {'error': f'No attention weights extracted for {data1.get("name","model1")}', 'similarity': 0.0}
    if not data2['weights']:
        return {'error': f'No attention weights extracted for {data2.get("name","model2")}', 'similarity': 0.0}

    subselect_indices, subselect_signs, base_model_is_first = _alignment_from_model_data(data1, data2, device)
    if subselect_indices is None or subselect_signs is None or base_model_is_first is None:
        return {
            'error': 'Unable to recover embedding LAP alignment from shared vocabulary',
            'similarity': 0.0,
        }

    # Compute QK CKA similarity with the paper's embedding-derived LAP alignment
    result = compute_qk_cka_similarity(
        data1['weights'], data2['weights'],
        subselect_indices, subselect_signs, base_model_is_first,
        device
    )

    result['model1'] = data1.get('name', 'model1')
    result['model2'] = data2.get('name', 'model2')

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

    subselect_indices, subselect_signs, base_model_is_first = _alignment_from_model_data(data1, data2, device)
    if subselect_indices is None or subselect_signs is None or base_model_is_first is None:
        return {
            'error': 'Unable to recover embedding LAP alignment from shared vocabulary',
            'similarity': 0.0,
        }

    # Stage 2: Compute QK CKA similarity
    # This applies D^T P^T W_A^T from Algorithm 1 using the shared-token
    # embedding LAP. If that LAP cannot be recovered, the caller receives an
    # explicit error instead of a direct-CKA surrogate.
    result = compute_qk_cka_similarity(
        data1['weights'], data2['weights'],
        subselect_indices, subselect_signs, base_model_is_first,
        device
    )

    result['model1'] = data1.get('name', 'model1')
    result['model2'] = data2.get('name', 'model2')

    return result


def _alignment_from_model_data(data1: Dict, data2: Dict, device: str = 'cpu'):
    """Recover Algorithm 1's P,D alignment from shared-token embeddings."""
    emb1 = data1.get('emb')
    emb2 = data2.get('emb')
    vocab1 = data1.get('vocab')
    vocab2 = data2.get('vocab')

    if emb1 is None or emb2 is None or not vocab1 or not vocab2:
        return None, None, None

    # Paper setting: all shared tokens. AWM_MAX_SHARED_TOKENS > 0 subsamples (ablation only).
    max_tokens = int(os.environ.get('AWM_MAX_SHARED_TOKENS', '0'))
    _, idx1, idx2 = find_overlapping_vocab(vocab1, vocab2, max_tokens=max_tokens)
    if not idx1 or not idx2:
        return None, None, None

    max1, max2 = emb1.shape[0], emb2.shape[0]
    valid = [(i, j) for i, j in zip(idx1, idx2) if i < max1 and j < max2]
    if len(valid) < 4:
        return None, None, None

    idx1_t = torch.tensor([i for i, _ in valid], dtype=torch.long)
    idx2_t = torch.tensor([j for _, j in valid], dtype=torch.long)
    shared_emb1 = emb1.index_select(0, idx1_t)
    shared_emb2 = emb2.index_select(0, idx2_t)

    # Algorithm 1 aligns a base model A onto a suspect model B. For different
    # hidden sizes, use the larger embedding space as the base and align it down
    # to the smaller target instead of silently disabling the LAP stage.
    if shared_emb1.shape[1] >= shared_emb2.shape[1]:
        indices, signs, _ = compute_embedding_alignment(shared_emb1, shared_emb2, device)
        return indices, signs, True

    indices, signs, _ = compute_embedding_alignment(shared_emb2, shared_emb1, device)
    return indices, signs, False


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

    # Normalized pAUC for FPR < 0.05, matching the paper's [0, 1] scale.
    fpr_limit = 0.05
    interp_tpr_at_limit = float(np.interp(fpr_limit, fpr, tpr))
    fpr_clip = np.concatenate([fpr[fpr < fpr_limit], [fpr_limit]])
    tpr_clip = np.concatenate([tpr[fpr < fpr_limit], [interp_tpr_at_limit]])
    pauc = float(auc(fpr_clip, tpr_clip) / fpr_limit) if len(fpr_clip) >= 2 else 0.0

    # TPR at 1% FPR
    tpr_at_1pct = float(np.interp(0.01, fpr, tpr))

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


# ---------------------------------------------------------------------------
# Lazy loading: only the word embeddings and the Q/K matrices are read.
# ---------------------------------------------------------------------------

_EMB_KEYS = (
    'model.embed_tokens.weight', 'gpt_neox.embed_in.weight', 'model.decoder.embed_tokens.weight',
    'transformer.wte.weight', 'model.language_model.embed_tokens.weight',
    'language_model.model.embed_tokens.weight', 'model.text_model.embed_tokens.weight',
)


_ST_DTYPES = {
    'BF16': torch.bfloat16, 'F16': torch.float16, 'F32': torch.float32, 'F64': torch.float64,
    'I64': torch.int64, 'I32': torch.int32, 'I16': torch.int16, 'I8': torch.int8, 'U8': torch.uint8,
    'BOOL': torch.bool,
}


def _st_header(path: str):
    """Parse a safetensors header: returns ({name: meta}, data_start_offset)."""
    import struct
    with open(path, 'rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]
        header = json.loads(f.read(n))
    header.pop('__metadata__', None)
    return header, 8 + n


def _st_read(path: str, header: Dict, base: int, names) -> Dict[str, torch.Tensor]:
    """Read the named tensors with plain sequential reads (no memory mapping,
    which is very slow on some network filesystems)."""
    out = {}
    with open(path, 'rb', buffering=0) as f:
        for name in sorted(names, key=lambda k: header[k]['data_offsets'][0]):
            meta = header[name]
            start, end = meta['data_offsets']
            buf = bytearray(end - start)
            f.seek(base + start)
            view, got = memoryview(buf), 0
            while got < len(buf):
                r = f.readinto(view[got:])
                if not r:
                    raise IOError(f'short read in {path}')
                got += r
            dt = _ST_DTYPES[meta['dtype']]
            t = torch.frombuffer(buf, dtype=dt) if len(buf) else torch.empty(0, dtype=dt)
            out[name] = t.reshape(meta['shape'])
    return out


def _tensor_index(directory_path: str) -> Dict[str, str]:
    """Map tensor name -> safetensors file for a checkpoint directory."""
    index = {}
    for fn in sorted(os.listdir(directory_path)):
        if fn.endswith('.safetensors'):
            header, _ = _st_header(os.path.join(directory_path, fn))
            for k in header:
                index[k] = fn
    return index


def load_model_data_lazy(model_path: str, keep_dtype=torch.bfloat16) -> Optional[Dict]:
    """Read only what Algorithm 1 needs: word embeddings, per-layer Q and K, vocab."""
    cfg_path = os.path.join(model_path, 'config.json')
    cfg = json.load(open(cfg_path)) if os.path.exists(cfg_path) else {}
    files = [fn for fn in sorted(os.listdir(model_path)) if fn.endswith('.safetensors')]
    if not files:  # .bin checkpoints: fall back to the full loader
        return load_model_data(model_path)
    headers = {fn: _st_header(os.path.join(model_path, fn)) for fn in files}
    heads = cfg.get('num_attention_heads')
    emb_name = None
    wanted = {fn: [] for fn in files}
    for fn, (header, _) in headers.items():
        for name in header:
            if name in _EMB_KEYS and emb_name is None:
                emb_name = name
                wanted[fn].append(name)
            elif re.search(r'\.(layers|h|blocks)\.(\d+)\.', name) and (
                    name.endswith(('self_attn.q_proj.weight', 'self_attn.k_proj.weight'))
                    or (name.endswith('attention.query_key_value.weight') and heads)):
                wanted[fn].append(name)
    tensors = {}
    for fn, names in wanted.items():
        header, base = headers[fn]
        tensors.update(_st_read(os.path.join(model_path, fn), header, base, names))

    emb = tensors[emb_name].to(keep_dtype) if emb_name is not None else None
    weights = collections.defaultdict(dict)
    for name, w in tensors.items():
        m = re.search(r'\.(layers|h|blocks)\.(\d+)\.', name)
        if not m:
            continue
        layer = int(m.group(2))
        if name.endswith('self_attn.q_proj.weight'):
            weights[layer]['q'] = w.to(keep_dtype)
        elif name.endswith('self_attn.k_proj.weight'):
            weights[layer]['k'] = w.to(keep_dtype)
        elif name.endswith('attention.query_key_value.weight'):
            # GPT-NeoX layout: rows grouped per head as [q(hd), k(hd), v(hd)]
            d_in = w.shape[1]
            hd = w.shape[0] // (3 * heads)
            w = w.reshape(heads, 3, hd, d_in)
            weights[layer]['q'] = w[:, 0].reshape(heads * hd, d_in).to(keep_dtype).clone()
            weights[layer]['k'] = w[:, 1].reshape(heads * hd, d_in).to(keep_dtype).clone()
    del tensors
    hidden_dim = emb.shape[1] if emb is not None else None
    return {
        'weights': dict(weights),
        'vocab': load_vocab_from_dir(model_path),
        'emb': emb,
        'hidden_dim': hidden_dim,
        'name': os.path.basename(os.path.normpath(model_path)),
        'path': model_path,
    }
