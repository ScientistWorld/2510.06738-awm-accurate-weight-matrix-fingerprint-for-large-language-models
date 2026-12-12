#!/usr/bin/env python3
"""Reference baselines for the lineage gym (self-contained; does not import method/).

    python3 baseline/lib_baselines.py VARIANT MANIFEST.json OUT.json

VARIANT
  raw_cosine  |cosine| between same-shaped Q/K matrices at the same layer index,
              in the stored coordinates (no alignment, no kernel); 0 if no
              layer is comparable. The naive weight comparison.
  no_lap      embedding-free comparison: unbiased linear CKA of Q/K in the
              stored hidden coordinates (wider model truncated), layers
              matched by index or by assignment when depths differ.
  biased_cka  embedding-LAP alignment kept, but the standard (biased) linear
              CKA estimator instead of the unbiased one.
"""

from __future__ import annotations

import collections
import json
import os
import re
import sys

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

EMB_KEYS = ("model.embed_tokens.weight", "gpt_neox.embed_in.weight", "transformer.wte.weight")


def load(model_dir: str) -> dict:
    from safetensors import safe_open
    cfg = json.load(open(os.path.join(model_dir, "config.json")))
    heads = cfg.get("num_attention_heads")
    files = [f for f in sorted(os.listdir(model_dir)) if f.endswith(".safetensors")]
    emb, qk = None, collections.defaultdict(dict)
    for fn in files:
        with safe_open(os.path.join(model_dir, fn), framework="pt") as f:
            for k in f.keys():
                if k in EMB_KEYS:
                    emb = f.get_tensor(k).to(torch.bfloat16)
                m = re.search(r"\.layers\.(\d+)\.", k)
                if not m:
                    continue
                layer = int(m.group(1))
                if k.endswith("self_attn.q_proj.weight"):
                    qk[layer]["q"] = f.get_tensor(k).to(torch.bfloat16)
                elif k.endswith("self_attn.k_proj.weight"):
                    qk[layer]["k"] = f.get_tensor(k).to(torch.bfloat16)
                elif k.endswith("attention.query_key_value.weight"):
                    w = f.get_tensor(k)
                    d = w.shape[1]
                    hd = w.shape[0] // (3 * heads)
                    w = w.reshape(heads, 3, hd, d)
                    qk[layer]["q"] = w[:, 0].reshape(-1, d).to(torch.bfloat16).clone()
                    qk[layer]["k"] = w[:, 1].reshape(-1, d).to(torch.bfloat16).clone()
    vocab = None
    tj = os.path.join(model_dir, "tokenizer.json")
    if os.path.exists(tj):
        v = json.load(open(tj, encoding="utf-8")).get("model", {}).get("vocab")
        if isinstance(v, dict):
            vocab = v
        elif isinstance(v, list):
            vocab = {item[0]: i for i, item in enumerate(v)}
    return {"emb": emb, "qk": dict(qk), "vocab": vocab}


def _hsic_u(K, L):
    m = K.shape[0]
    K = K.clone()
    L = L.clone()
    K.fill_diagonal_(0)
    L.fill_diagonal_(0)
    return ((K * L).sum() + K.sum() * L.sum() / ((m - 1) * (m - 2)) - 2.0 / (m - 2) * (K @ L).sum()) / (m * (m - 3))


def ucka(X, Y):
    K, L = X @ X.T, Y @ Y.T
    a, b, c = _hsic_u(K, L), _hsic_u(K, K), _hsic_u(L, L)
    if b <= 1e-12 or c <= 1e-12:
        return 0.0
    return float(a / torch.sqrt(b * c))


def bcka(X, Y):
    X = X - X.mean(0, keepdim=True)
    Y = Y - Y.mean(0, keepdim=True)
    h = (Y.T @ X).pow(2).sum()
    v1 = (X.T @ X).pow(2).sum()
    v2 = (Y.T @ Y).pow(2).sum()
    if v1 <= 1e-20 or v2 <= 1e-20:
        return 0.0
    return float(h / torch.sqrt(v1 * v2))


def lap_alignment(A, B, dev):
    """Columns of the wider model matched to the narrower one by LAP on |cos|."""
    if A["vocab"] is None or B["vocab"] is None or A["emb"] is None or B["emb"] is None:
        return None
    shared = sorted(set(A["vocab"]) & set(B["vocab"]))
    pairs = [(A["vocab"][t], B["vocab"][t]) for t in shared
             if A["vocab"][t] < A["emb"].shape[0] and B["vocab"][t] < B["emb"].shape[0]]
    if len(pairs) < 4:
        return None
    ia = torch.tensor([p[0] for p in pairs])
    ib = torch.tensor([p[1] for p in pairs])
    ea = F.normalize(A["emb"].index_select(0, ia).float().to(dev), dim=0)
    eb = F.normalize(B["emb"].index_select(0, ib).float().to(dev), dim=0)
    a_wide = ea.shape[1] >= eb.shape[1]
    C = (ea.T @ eb) if a_wide else (eb.T @ ea)
    Cn = C.cpu().numpy()
    r, c = linear_sum_assignment(-np.abs(Cn))
    order = np.argsort(c)
    src = r[order]
    sign = np.sign(Cn[src, c[order]])
    sign[sign == 0] = 1
    return a_wide, torch.tensor(src, device=dev), torch.tensor(sign, dtype=torch.float32, device=dev)


def compare_qk(A, B, dev, align, kernel):
    la, lb = sorted(A["qk"]), sorted(B["qk"])
    da = {l: {n: t.float().to(dev) for n, t in A["qk"][l].items()} for l in la}
    db = {l: {n: t.float().to(dev) for n, t in B["qk"][l].items()} for l in lb}

    def one(l1, l2):
        out = []
        for n in ("q", "k"):
            x, y = da[l1].get(n), db[l2].get(n)
            if x is None or y is None:
                return None
            if align is None:  # stored coordinates; wider truncated
                w = min(x.shape[1], y.shape[1])
                x, y = x[:, :w], y[:, :w]
            else:
                a_wide, idx, sg = align
                if a_wide:
                    x = x.index_select(1, idx) * sg
                else:
                    y = y.index_select(1, idx) * sg
            out.append(abs(kernel(x.T, y.T)))
        return sum(out) / 2

    if len(la) == len(lb):
        vals = [one(l, l) for l in la]
    else:
        M = np.full((len(la), len(lb)), -1.0)
        for i, l1 in enumerate(la):
            for j, l2 in enumerate(lb):
                v = one(l1, l2)
                M[i, j] = -1.0 if v is None else v
        r, c = linear_sum_assignment(-M)
        vals = [M[i, j] for i, j in zip(r, c) if M[i, j] >= 0]
    vals = [v for v in vals if v is not None]
    return float(np.mean(vals)) if vals else 0.0


def raw_cosine(A, B, dev):
    vals = []
    for l in sorted(set(A["qk"]) & set(B["qk"])):
        per = []
        for n in ("q", "k"):
            x, y = A["qk"][l].get(n), B["qk"][l].get(n)
            if x is None or y is None or x.shape != y.shape:
                continue
            per.append(abs(float(F.cosine_similarity(x.float().flatten().to(dev), y.float().flatten().to(dev), dim=0))))
        if per:
            vals.append(sum(per) / len(per))
    return float(np.mean(vals)) if vals else 0.0


def score(variant, A, B, dev):
    if variant == "raw_cosine":
        return raw_cosine(A, B, dev)
    if variant == "no_lap":
        return compare_qk(A, B, dev, None, ucka)
    if variant == "biased_cka":
        al = lap_alignment(A, B, dev)
        return 0.0 if al is None else compare_qk(A, B, dev, al, bcka)
    raise ValueError(variant)


def main():
    variant, manifest, out = sys.argv[1:4]
    m = json.load(open(manifest))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cache = collections.OrderedDict()

    def get(mid):
        if mid not in cache:
            cache[mid] = load(m["models"][mid])
            while len(cache) > 16:
                cache.popitem(last=False)
        cache.move_to_end(mid)
        return cache[mid]

    res = {}
    for p in sorted(m["pairs"], key=lambda p: (p["model_a"], p["model_b"])):
        s = score(variant, get(p["model_a"]), get(p["model_b"]), dev)
        res[p["pair_id"]] = min(1.0, max(0.0, s))
        print(f"  {variant} {p['pair_id']} {res[p['pair_id']]:.6f}", flush=True)
    json.dump(res, open(out, "w"))


if __name__ == "__main__":
    main()
