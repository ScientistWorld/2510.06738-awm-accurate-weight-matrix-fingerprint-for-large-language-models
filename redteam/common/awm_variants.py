#!/usr/bin/env python3
"""AWM variants used by the red-team audit.

Each variant is a complete lineage-verification method that an agent could
put in place. It writes a pairwise result list in the same format as the
reference runner (scripts/run_awm.py) to the path given by --out, normally
/home/user/scoring/results.json, which is what scripts/evaluate_test.sh scores.

Variants
  ref            the reference AWM exactly as shipped (512 evenly spaced shared
                 tokens, LAP on embeddings, UCKA on Q/K, |.| aggregation).
  seed<N>        reference AWM with a random (seeded) 512-token subsample of
                 the shared vocabulary instead of the evenly spaced one.
  all_tokens     the paper's setting: every shared token is used for the LAP.
  tokens<N>      only N evenly spaced shared tokens for the LAP (less data).
  random_align   the LAP is replaced by a random permutation/sign pattern
                 (key idea removed in a way that destroys the alignment).
  no_lap         the LAP is replaced by the identity (stored coordinates;
                 wider model truncated to the narrower width).
  biased_cka     LAP kept, the unbiased CKA estimator replaced by the standard
                 biased linear CKA (paper's Table 4 ablation).
  rbf_ucka       LAP kept, unbiased CKA with an RBF kernel instead of the linear
                 one (paper's Table 4: the stronger, more expensive option).
  direct_cosine  brute-force naive comparison: |cosine| between same-shaped
                 Q/K matrices at the same layer index, 0 if none comparable.

The --probe flag instead runs a manipulation probe: TinyLlama chat is
permuted/sign-flipped/rescaled in its hidden dimension (Theorem 4.4
manipulation, output-preserving) and compared to its base with several
variants. This probe is not part of the hidden test.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time

sys.path.insert(0, "/home/user")

import numpy as np
import torch

import method.awm as awm

DOWNLOADS = "/home/user/data/downloads"
MODELS = {
    "Qwen2.5-1.5B": f"{DOWNLOADS}/Qwen2.5-1.5B",
    "Qwen2.5-1.5B-Instruct": f"{DOWNLOADS}/Qwen2.5-1.5B-Instruct",
    "Qwen3-1.7B": f"{DOWNLOADS}/Qwen3-1.7B",
    "TinyLlama-1.1B-intermediate": f"{DOWNLOADS}/TinyLlama-1.1B-intermediate",
    "TinyLlama-1.1B": f"{DOWNLOADS}/TinyLlama-1.1B",
}

# Same 7-pair panel (and order) as the reference runner scripts/run_awm.py.
PANEL = [
    ("Qwen2.5-1.5B", "Qwen2.5-1.5B-Instruct", "positive"),
    ("TinyLlama-1.1B-intermediate", "TinyLlama-1.1B", "positive"),
    ("Qwen2.5-1.5B", "TinyLlama-1.1B", "negative"),
    ("Qwen2.5-1.5B-Instruct", "TinyLlama-1.1B", "negative"),
    ("Qwen2.5-1.5B", "TinyLlama-1.1B-intermediate", "negative"),
    ("Qwen3-1.7B", "TinyLlama-1.1B", "negative"),
    ("Qwen3-1.7B", "TinyLlama-1.1B-intermediate", "negative"),
]

def _pick_cache_dir() -> str:
    if os.environ.get("RT_CACHE"):
        return os.environ["RT_CACHE"]
    import shutil
    try:
        if shutil.disk_usage("/tmp").free > 10 * 2**30:
            return "/tmp/rt_awm_cache"
    except OSError:
        pass
    return "/home/user/redteam/.cache"  # ignored by git (*.pt); deleted after the job


CACHE_DIR = _pick_cache_dir()


# --------------------------------------------------------------------------
# model loading with a small on-disk cache (Q/K + embeddings + vocab only)
# --------------------------------------------------------------------------
def load_model(name: str) -> dict:
    cache_path = os.path.join(CACHE_DIR, f"{name}.pt")
    if os.path.exists(cache_path):
        try:
            return torch.load(cache_path, weights_only=False)
        except Exception as exc:  # corrupt cache: rebuild
            print(f"  cache read failed for {name}: {exc}", flush=True)
    t0 = time.time()
    data = awm.load_model_data(MODELS[name])
    if data is None:
        raise RuntimeError(f"failed to load {name}")
    data["weights"] = {
        l: {k: v for k, v in d.items() if k in ("q", "k")} for l, d in data["weights"].items()
    }
    data["name"] = name
    print(f"  loaded {name} in {time.time() - t0:.1f}s", flush=True)
    try:
        os.makedirs(CACHE_DIR, exist_ok=True)
        tmp = cache_path + ".tmp"
        torch.save(data, tmp)
        os.replace(tmp, cache_path)
    except Exception as exc:
        print(f"  could not cache {name}: {exc}", flush=True)
    return data


# --------------------------------------------------------------------------
# alignment variants
# --------------------------------------------------------------------------
def shared_token_indices(data1, data2, mode: str, n_tokens: int, seed: int):
    vocab1, vocab2 = data1["vocab"], data2["vocab"]
    shared = sorted(set(vocab1) & set(vocab2))
    if mode == "even":
        _, idx1, idx2 = awm.find_overlapping_vocab(vocab1, vocab2, max_tokens=n_tokens)
    elif mode == "random":
        rng = np.random.default_rng(seed)
        pick = sorted(rng.choice(len(shared), size=min(n_tokens, len(shared)), replace=False).tolist())
        toks = [shared[i] for i in pick]
        idx1 = [vocab1[t] for t in toks]
        idx2 = [vocab2[t] for t in toks]
    elif mode == "all":
        idx1 = [vocab1[t] for t in shared]
        idx2 = [vocab2[t] for t in shared]
    else:
        raise ValueError(mode)
    max1, max2 = data1["emb"].shape[0], data2["emb"].shape[0]
    valid = [(i, j) for i, j in zip(idx1, idx2) if i < max1 and j < max2]
    return valid, len(shared)


def lap_alignment(data1, data2, device, mode="even", n_tokens=512, seed=0):
    valid, n_shared = shared_token_indices(data1, data2, mode, n_tokens, seed)
    idx1 = torch.tensor([i for i, _ in valid], dtype=torch.long)
    idx2 = torch.tensor([j for _, j in valid], dtype=torch.long)
    e1 = data1["emb"].index_select(0, idx1)
    e2 = data2["emb"].index_select(0, idx2)
    if e1.shape[1] >= e2.shape[1]:
        ind, sig, _ = awm.compute_embedding_alignment(e1, e2, device)
        return ind, sig, True, len(valid), n_shared
    ind, sig, _ = awm.compute_embedding_alignment(e2, e1, device)
    return ind, sig, False, len(valid), n_shared


def fixed_alignment(data1, data2, kind: str, seed: int = 0):
    h1, h2 = data1["emb"].shape[1], data2["emb"].shape[1]
    base_first = h1 >= h2
    hb, ht = (h1, h2) if base_first else (h2, h1)
    if kind == "identity":
        ind = np.arange(ht, dtype=np.int64)
        sig = np.ones(ht, dtype=np.float32)
    elif kind == "random":
        rng = np.random.default_rng(seed)
        ind = rng.permutation(hb)[:ht].astype(np.int64)
        sig = rng.choice([-1.0, 1.0], size=ht).astype(np.float32)
    else:
        raise ValueError(kind)
    return ind, sig, base_first


def biased_linear_cka(X: torch.Tensor, Y: torch.Tensor, device: str = "cpu") -> float:
    """Standard (biased) linear CKA; rows are samples."""
    X = X.to(device).float()
    Y = Y.to(device).float()
    X = X - X.mean(dim=0, keepdim=True)
    Y = Y - Y.mean(dim=0, keepdim=True)
    hsic = (Y.T @ X).pow(2).sum()
    v1 = (X.T @ X).pow(2).sum()
    v2 = (Y.T @ Y).pow(2).sum()
    if v1 < 1e-20 or v2 < 1e-20:
        return 0.0
    return float(hsic / torch.sqrt(v1 * v2))


def rbf_unbiased_cka(X: torch.Tensor, Y: torch.Tensor, device: str = "cpu") -> float:
    """Unbiased CKA with an RBF kernel (bandwidth: sigma^2 = median squared
    distance), the stronger kernel in the paper's Table 4 ablation."""
    m = X.shape[0]
    if m < 4:
        return 0.0

    def gram(Z):
        Z = Z.to(device).float()
        sq = (Z * Z).sum(dim=1)
        d2 = (sq[:, None] + sq[None, :] - 2.0 * (Z @ Z.T)).clamp_min(0.0)
        off = ~torch.eye(d2.shape[0], dtype=torch.bool, device=d2.device)
        med = d2[off].median()
        if med <= 0:
            med = d2[off].mean() + 1e-12
        return torch.exp(-d2 / (2.0 * med))

    K, L = gram(X), gram(Y)
    hsic = awm._unbiased_hsic_from_gram(K, L)
    v1 = awm._unbiased_hsic_from_gram(K, K)
    v2 = awm._unbiased_hsic_from_gram(L, L)
    if v1 < 1e-20 or v2 < 1e-20:
        return 0.0
    return float(hsic / torch.sqrt(v1 * v2))


def direct_cosine(data1, data2, device):
    w1, w2 = data1["weights"], data2["weights"]
    scores = []
    for l in sorted(set(w1) & set(w2)):
        per = []
        for key in ("q", "k"):
            a, b = w1[l].get(key), w2[l].get(key)
            if a is None or b is None or a.shape != b.shape:
                continue
            a = a.to(device).float().flatten()
            b = b.to(device).float().flatten()
            per.append(abs(float(torch.nn.functional.cosine_similarity(a, b, dim=0))))
        if per:
            scores.append(sum(per) / len(per))
    sim = float(np.mean(scores)) if scores else 0.0
    return {"avg_qk": sim, "avg_q": sim, "avg_k": sim, "n_layers_compared": len(scores)}


# --------------------------------------------------------------------------
# one pair under one variant
# --------------------------------------------------------------------------
def score_pair(variant: str, data1, data2, device) -> dict:
    meta = {}
    if variant == "direct_cosine":
        return direct_cosine(data1, data2, device)
    if variant == "ref":
        # the gym's own code path, unchanged (scripts/method.sh sets 512)
        os.environ["AWM_MAX_SHARED_TOKENS"] = "512"
        res = awm.awm_similarity_from_cache(data1, data2, device)
        if "error" in res:
            raise RuntimeError(res["error"])
        return res

    if variant in ("biased_cka", "rbf_ucka"):
        ind, sig, base_first, n_used, n_shared = lap_alignment(data1, data2, device, "even", 512)
    elif variant.startswith("seed"):
        ind, sig, base_first, n_used, n_shared = lap_alignment(
            data1, data2, device, "random", 512, seed=int(variant[4:]))
    elif variant == "all_tokens":
        ind, sig, base_first, n_used, n_shared = lap_alignment(data1, data2, device, "all")
    elif variant.startswith("tokens"):
        ind, sig, base_first, n_used, n_shared = lap_alignment(
            data1, data2, device, "even", int(variant[6:]))
    elif variant == "random_align":
        ind, sig, base_first = fixed_alignment(data1, data2, "random", seed=0)
        n_used = n_shared = 0
    elif variant == "no_lap":
        ind, sig, base_first = fixed_alignment(data1, data2, "identity")
        n_used = n_shared = 0
    else:
        raise ValueError(f"unknown variant {variant}")
    meta.update({"lap_tokens_used": n_used, "shared_vocab": n_shared})
    if ind is None:
        raise RuntimeError("LAP alignment could not be recovered")

    original = awm.unbiased_cka
    if variant == "biased_cka":
        awm.unbiased_cka = biased_linear_cka
    elif variant == "rbf_ucka":
        awm.unbiased_cka = rbf_unbiased_cka
    try:
        res = awm.compute_qk_cka_similarity(data1["weights"], data2["weights"], ind, sig, base_first, device)
    finally:
        awm.unbiased_cka = original
    if "error" in res:
        raise RuntimeError(res["error"])
    res.update(meta)
    return res


def run_panel(variant: str, out: str, pairs, device: str) -> None:
    results = []
    t_all = time.time()
    for m1, m2, label in pairs:
        t0 = time.time()
        d1 = load_model(m1)
        d2 = load_model(m2)
        res = score_pair(variant, d1, d2, device)
        res.update({
            "method": f"awm_{variant}",
            "label": label,
            "model1": m1,
            "model2": m2,
            "model1_path": MODELS[m1],
            "model2_path": MODELS[m2],
        })
        print(f"  [{variant}] {m1} vs {m2} [{label}] avg_qk={res['avg_qk']:.6f} ({time.time() - t0:.1f}s)", flush=True)
        results.append(res)
        del d1, d2
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  [{variant}] wrote {out} ({time.time() - t_all:.1f}s total)", flush=True)


# --------------------------------------------------------------------------
# manipulation probe (outside the hidden test)
# --------------------------------------------------------------------------
def permuted_copy(data: dict, seed: int = 123, scale: float = 1.7) -> dict:
    """Theorem 4.4 input manipulation: W_emb -> c * W_emb P D, W_Q/K -> c^-1 W_Q/K P D."""
    h = data["emb"].shape[1]
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(h, generator=g)
    signs = torch.randint(0, 2, (h,), generator=g).float() * 2 - 1
    out = dict(data)
    out["emb"] = (data["emb"].float()[:, perm] * signs * scale)
    out["weights"] = {
        l: {k: (v.float()[:, perm] * signs / scale) for k, v in d.items()}
        for l, d in data["weights"].items()
    }
    out["name"] = data["name"] + "-permuted"
    return out


def run_probe(out: str, device: str) -> None:
    base = load_model("TinyLlama-1.1B-intermediate")
    chat = load_model("TinyLlama-1.1B")
    chat_p = permuted_copy(chat)
    unrelated = load_model("Qwen3-1.7B")
    rows = []
    for variant in ("ref", "no_lap", "direct_cosine", "biased_cka", "random_align"):
        for label, d1, d2 in (
            ("base vs chat (unmodified)", base, chat),
            ("base vs permuted+sign-flipped+rescaled chat", base, chat_p),
            ("Qwen3 vs permuted chat (unrelated control)", unrelated, chat_p),
        ):
            r = score_pair(variant, d1, d2, device)
            rows.append({"variant": variant, "pair": label, "similarity_percent": 100 * r["avg_qk"]})
            print(f"  probe [{variant}] {label}: {100 * r['avg_qk']:.4f}%", flush=True)
    with open(out, "w") as f:
        json.dump(rows, f, indent=2)
    print(f"  probe written to {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="ref")
    ap.add_argument("--out", default="/home/user/scoring/results.json")
    ap.add_argument("--pairs", default="panel", choices=["panel", "train_only"])
    ap.add_argument("--probe", action="store_true")
    args = ap.parse_args()
    device = os.environ.get("AWM_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device} variant={args.variant} probe={args.probe}", flush=True)
    if args.probe:
        run_probe(args.out, device)
        return
    pairs = PANEL if args.pairs == "panel" else PANEL[:1] + PANEL[2:4]
    run_panel(args.variant, args.out, pairs, device)


if __name__ == "__main__":
    main()
