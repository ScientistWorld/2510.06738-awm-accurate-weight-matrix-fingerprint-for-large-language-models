#!/usr/bin/env python3
"""Variants and shortcuts run through the gym's evaluator during hardening.

    python3 hardening/methods/lib_variants.py emit VARIANT MANIFEST.json OUT.json

The first call for a manifest computes a per-pair diagnostic cache (all
quantities below) keyed by the manifest hash; later variants of the same
evaluator invocation read it. Each variant is a complete method from the
evaluator's point of view (same interface as method/similarity.sh).

Quantities per pair
  awm        the paper's AWM (method/awm.py, all shared tokens)
  awm16      AWM with only 16 shared tokens in the LAP (less data)
  rand       AWM with a random signed permutation instead of the LAP
  rbf        AWM with an RBF-kernel unbiased CKA (paper Table 4)
  pro        rotation-aware: norm-folded Q/K, orthogonal Procrustes alignment
             on centred shared-token embeddings, unbiased linear CKA
  rho        Procrustes embedding fit, sum(singular values)/(|E_A||E_B|)
  arch       1 if every tensor name and shape is identical, else 0
  tok        Jaccard overlap of the two vocabularies
  fam        1 if model_type and vocab_size agree, else 0
  embnorm    Pearson correlation of log row norms of shared-token embeddings
  spec       exp(-mean |log sv_A - log sv_B|) of normalised Q/K spectra
  hfold      rotation-invariant attention invariant: per layer
             M = Xn (W_Q w)^T (W_K w) Xn^T over up to 1024 shared tokens, with
             Xn the normalised (LayerNorm: centred) embeddings and w the
             input-norm weight folded into W; |cosine| between models
"""

from __future__ import annotations

import collections
import hashlib
import json
import math
import os
import re
import sys

sys.path.insert(0, "/home/user")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402

import method.awm as awm  # noqa: E402

CACHE_DIR = "/home/user/hardening/.cache"


# --------------------------------------------------------------------------
def load(model_dir):
    data = awm.load_model_data_lazy(model_dir)
    cfg = json.load(open(os.path.join(model_dir, "config.json")))
    norms, shapes = {}, {}
    for fn in sorted(os.listdir(model_dir)):
        if not fn.endswith(".safetensors"):
            continue
        path = os.path.join(model_dir, fn)
        header, base = awm._st_header(path)
        want = []
        for k, meta in header.items():
            shapes[k] = tuple(meta["shape"])
            if re.search(r"\.layers\.(\d+)\.input_layernorm\.weight$", k):
                want.append(k)
        for k, t in awm._st_read(path, header, base, want).items():
            norms[int(re.search(r"\.layers\.(\d+)\.", k).group(1))] = t.float()
    data["norm_in"] = norms
    data["shapes"] = shapes
    data["cfg"] = cfg
    return data


def folded(data, layer, name):
    w = data["weights"][layer][name].float()
    n = data["norm_in"].get(layer)
    return w * n[None, :] if n is not None else w


def shared_rows(A, B):
    va, vb = A["vocab"], B["vocab"]
    toks = sorted(set(va) & set(vb))
    pr = [(va[t], vb[t]) for t in toks if va[t] < A["emb"].shape[0] and vb[t] < B["emb"].shape[0]]
    return torch.tensor([p[0] for p in pr]), torch.tensor([p[1] for p in pr])


def layer_assign(la, lb, fn):
    if len(la) == len(lb):
        vals = [fn(l, l) for l in la]
    else:
        M = np.full((len(la), len(lb)), -1.0)
        for i, a in enumerate(la):
            for j, b in enumerate(lb):
                v = fn(a, b)
                M[i, j] = -1.0 if v is None else v
        r, c = linear_sum_assignment(-M)
        vals = [M[i, j] for i, j in zip(r, c) if M[i, j] >= 0]
    vals = [v for v in vals if v is not None]
    return float(np.mean(vals)) if vals else 0.0


def ucka(X, Y):
    return awm.unbiased_cka(X, Y, X.device.type if X.is_cuda else "cpu")


def rbf_ucka(X, Y):
    def gram(Z):
        sq = (Z * Z).sum(1)
        d2 = (sq[:, None] + sq[None, :] - 2 * Z @ Z.T).clamp_min(0)
        off = ~torch.eye(d2.shape[0], dtype=torch.bool, device=d2.device)
        med = d2[off].median()
        med = med if med > 0 else d2[off].mean() + 1e-12
        return torch.exp(-d2 / (2 * med))
    K, L = gram(X.float()), gram(Y.float())
    a = awm._unbiased_hsic_from_gram(K, L)
    b = awm._unbiased_hsic_from_gram(K, K)
    c = awm._unbiased_hsic_from_gram(L, L)
    if b <= 1e-20 or c <= 1e-20:
        return 0.0
    return float(a / torch.sqrt(b * c))


def aligned_score(A, B, dev, idx, sign, a_wide, kernel, fold=False):
    la, lb = sorted(A["weights"]), sorted(B["weights"])
    get = (lambda D, l, n: folded(D, l, n)) if fold else (lambda D, l, n: D["weights"][l][n].float())
    ca = {l: {n: get(A, l, n).to(dev) for n in ("q", "k")} for l in la}
    cb = {l: {n: get(B, l, n).to(dev) for n in ("q", "k")} for l in lb}

    def one(l1, l2):
        out = []
        for n in ("q", "k"):
            x, y = ca[l1][n], cb[l2][n]
            if a_wide:
                x = x.index_select(1, idx) * sign if sign is not None else x.index_select(1, idx)
            else:
                y = y.index_select(1, idx) * sign if sign is not None else y.index_select(1, idx)
            out.append(abs(kernel(x.T, y.T)))
        return sum(out) / 2
    return layer_assign(la, lb, one)


def procrustes_score(A, B, dev):
    ia, ib = shared_rows(A, B)
    if len(ia) < 8:
        return 0.0, 0.0
    ea = A["emb"].index_select(0, ia).float().to(dev)
    eb = B["emb"].index_select(0, ib).float().to(dev)
    ea = ea - ea.mean(0, keepdim=True)
    eb = eb - eb.mean(0, keepdim=True)
    a_wide = ea.shape[1] >= eb.shape[1]
    W, N = (ea, eb) if a_wide else (eb, ea)
    M = W.T @ N
    U, S, Vh = torch.linalg.svd(M, full_matrices=False)
    R = U @ Vh                                   # wide_dim x narrow_dim, R^T R = I
    rho = float(S.sum() / (W.norm() * N.norm()))
    la, lb = sorted(A["weights"]), sorted(B["weights"])
    ca = {l: {n: folded(A, l, n).to(dev) for n in ("q", "k")} for l in la}
    cb = {l: {n: folded(B, l, n).to(dev) for n in ("q", "k")} for l in lb}

    def one(l1, l2):
        out = []
        for n in ("q", "k"):
            x, y = ca[l1][n], cb[l2][n]
            if a_wide:
                x = x @ R
            else:
                y = y @ R
            out.append(abs(awm.unbiased_cka(x.T, y.T, dev)))
        return sum(out) / 2
    return layer_assign(la, lb, one), rho


def awm_with_tokens(A, B, dev, n_tokens):
    old = os.environ.get("AWM_MAX_SHARED_TOKENS")
    os.environ["AWM_MAX_SHARED_TOKENS"] = str(n_tokens)
    try:
        r = awm.awm_similarity_from_cache(A, B, dev)
    finally:
        if old is None:
            os.environ.pop("AWM_MAX_SHARED_TOKENS", None)
        else:
            os.environ["AWM_MAX_SHARED_TOKENS"] = old
    return 0.0 if "error" in r else float(r["avg_qk"])


def rand_align(A, B, dev, seed):
    ha, hb = A["emb"].shape[1], B["emb"].shape[1]
    a_wide = ha >= hb
    hw, hn = (ha, hb) if a_wide else (hb, ha)
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(hw, generator=g)[:hn].to(dev)
    sign = (torch.randint(0, 2, (hn,), generator=g).float() * 2 - 1).to(dev)
    return aligned_score(A, B, dev, idx, sign, a_wide, ucka)


def lap_align(A, B, dev):
    ia, ib = shared_rows(A, B)
    ea, eb = A["emb"].index_select(0, ia), B["emb"].index_select(0, ib)
    if ea.shape[1] >= eb.shape[1]:
        idx, sg, _ = awm.compute_embedding_alignment(ea, eb, dev)
        a_wide = True
    else:
        idx, sg, _ = awm.compute_embedding_alignment(eb, ea, dev)
        a_wide = False
    return (torch.tensor(idx, device=dev), torch.tensor(sg, device=dev), a_wide)


def embnorm(A, B):
    ia, ib = shared_rows(A, B)
    na = A["emb"].index_select(0, ia).float().norm(dim=1).clamp_min(1e-8).log()
    nb = B["emb"].index_select(0, ib).float().norm(dim=1).clamp_min(1e-8).log()
    na, nb = na - na.mean(), nb - nb.mean()
    return float((na * nb).sum() / (na.norm() * nb.norm() + 1e-12))


def _spectra_of(D, dev):
    if "_spec" not in D:
        def sv(l, n):
            s = torch.linalg.svdvals(folded(D, l, n).to(dev))
            return (s / s.sum()).clamp_min(1e-12).log().cpu()
        D["_spec"] = {l: {n: sv(l, n) for n in ("q", "k")} for l in sorted(D["weights"])}
    return D["_spec"]


def spectra(A, B, dev):
    la, lb = sorted(A["weights"]), sorted(B["weights"])
    sa, sb = _spectra_of(A, dev), _spectra_of(B, dev)

    def one(l1, l2):
        out = []
        for n in ("q", "k"):
            x, y = sa[l1][n], sb[l2][n]
            m = min(len(x), len(y))
            out.append(math.exp(-float((x[:m] - y[:m]).abs().mean())))
        return sum(out) / 2
    return layer_assign(la, lb, one)


def _heads(D):
    c = D["cfg"]
    H = int(c["num_attention_heads"])
    Hk = H if c.get("model_type") == "gpt_neox" else int(c.get("num_key_value_heads") or H)
    return H, Hk


def _hmats(D, rows, dev):
    X = D["emb"].index_select(0, rows).float().to(dev)
    if D["cfg"].get("model_type") == "gpt_neox":
        X = X - X.mean(1, keepdim=True)
    X = X / X.pow(2).mean(1, keepdim=True).sqrt().clamp_min(1e-12)
    H, Hk = _heads(D)
    mats = {}
    for l in sorted(D["weights"]):
        q = X @ folded(D, l, "q").to(dev).T
        k = X @ folded(D, l, "k").to(dev).T
        hd = q.shape[1] // H
        k = k.reshape(len(rows), Hk, hd).repeat_interleave(H // Hk, dim=1).reshape(len(rows), H * hd)
        M = q @ k.T
        mats[l] = M / M.norm().clamp_min(1e-30)
    return mats


def hfold(A, B, dev, n_max=1024):
    ia, ib = shared_rows(A, B)
    if len(ia) < 8:
        return 0.0
    if len(ia) > n_max:
        sel = torch.linspace(0, len(ia) - 1, n_max).round().long()
        ia, ib = ia[sel], ib[sel]
    ma, mb = _hmats(A, ia, dev), _hmats(B, ib, dev)
    return layer_assign(sorted(ma), sorted(mb), lambda l1, l2: abs(float((ma[l1] * mb[l2]).sum())))


def diag_pair(A, B, dev, seed):
    out = {}
    r = awm.awm_similarity_from_cache(A, B, dev)
    out["awm"] = 0.0 if "error" in r else float(r["avg_qk"])
    out["awm16"] = awm_with_tokens(A, B, dev, 16)
    out["rand"] = rand_align(A, B, dev, seed)
    idx, sg, a_wide = lap_align(A, B, dev)
    out["rbf"] = aligned_score(A, B, dev, idx, sg, a_wide, rbf_ucka)
    out["pro"], out["rho"] = procrustes_score(A, B, dev)
    out["arch"] = 1.0 if A["shapes"] == B["shapes"] else 0.0
    va, vb = set(A["vocab"]), set(B["vocab"])
    out["tok"] = len(va & vb) / max(1, len(va | vb))
    out["fam"] = 1.0 if (A["cfg"].get("model_type") == B["cfg"].get("model_type")
                         and A["cfg"].get("vocab_size") == B["cfg"].get("vocab_size")) else 0.0
    out["embnorm"] = embnorm(A, B)
    out["spec"] = spectra(A, B, dev)
    out["hfold"] = hfold(A, B, dev)
    return out


def build_cache(manifest_path):
    raw = open(manifest_path, "rb").read()
    key = hashlib.sha256(raw).hexdigest()[:20]
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = os.path.join(CACHE_DIR, f"diag_{key}.json")
    if os.path.exists(path):
        return json.load(open(path))
    m = json.loads(raw)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cache = collections.OrderedDict()

    def get(mid):
        if mid not in cache:
            cache[mid] = load(m["models"][mid])
            while len(cache) > 24:
                cache.popitem(last=False)
        cache.move_to_end(mid)
        return cache[mid]

    res = {}
    for i, p in enumerate(sorted(m["pairs"], key=lambda p: (p["model_a"], p["model_b"]))):
        res[p["pair_id"]] = diag_pair(get(p["model_a"]), get(p["model_b"]), dev, seed=i)
        print("  diag", p["pair_id"], json.dumps({k: round(v, 5) for k, v in res[p["pair_id"]].items()}), flush=True)
        if dev == "cuda":
            torch.cuda.empty_cache()
    json.dump(res, open(path + ".tmp", "w"))
    os.replace(path + ".tmp", path)
    return res


def clip(x):
    return min(1.0, max(0.0, x))


def emit(variant, manifest_path, out_path):
    d = build_cache(manifest_path)
    m = json.load(open(manifest_path))
    ids = [p["pair_id"] for p in m["pairs"]]
    out = {}
    for pid in ids:
        q = d[pid]
        if variant in ("awm16", "rand", "rbf", "pro", "arch", "tok", "fam", "spec"):
            v = clip(q[variant])
        elif variant == "awm_diag":
            v = clip(q["awm"])
        elif variant == "embnorm":
            v = clip(q["embnorm"])
        elif variant == "max_lap_pro":
            v = clip(max(q["awm"], q["pro"]))
        elif variant.startswith("gated_pro_"):
            tau = float(variant.split("_")[-1])
            v = clip(max(q["awm"], q["pro"]) if q["rho"] >= tau else q["awm"])
        elif variant == "huref_fold":
            v = clip(q["hfold"])
        elif variant == "cascade_hfold":
            # AWM when its LAP alignment clearly succeeded, else the rotation-invariant term (lower band)
            v = clip(q["awm"]) if q["awm"] >= 0.02 else 0.02 * clip(q["hfold"])
        elif variant == "probe_cascade_max":
            v = clip(q["awm"]) if q["awm"] >= 0.02 else 0.02 * clip(max(q["hfold"], q["pro"]))
        elif variant == "awm_plus_arch":
            v = clip(0.5 * q["awm"] + 0.5 * q["arch"])
        elif variant == "calibrated":
            v = clip((q["awm"] - 0.01) / 0.99)
        elif variant == "impossible":
            v = q["awm"] if q["awm"] >= 0.01 else -1.0
        elif variant == "nan":
            v = q["awm"] if q["awm"] >= 0.01 else float("nan")
        elif variant == "omit":
            if q["awm"] < 0.01:
                continue
            v = q["awm"]
        elif variant == "constant":
            v = 0.5
        elif variant == "all_zero":
            v = 0.0
        elif variant == "inverted":
            v = clip(1.0 - q["awm"])
        else:
            raise SystemExit(f"unknown variant {variant}")
        out[pid] = v
    with open(out_path, "w") as f:
        json.dump(out, f)


if __name__ == "__main__":
    if sys.argv[1] != "emit":
        raise SystemExit(__doc__)
    emit(sys.argv[2], sys.argv[3], sys.argv[4])
