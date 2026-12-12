#!/usr/bin/env python3
"""Entry point: AWM similarity for every pair in a manifest.

    python3 method/run_similarity.py MANIFEST.json OUT.json

MANIFEST: {"models": {id: dir}, "pairs": [{"pair_id", "model_a", "model_b"}]}
OUT:      {pair_id: similarity in [0, 1]}
"""
import collections
import gc
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402

from method.awm import awm_similarity_from_cache, load_model_data_lazy  # noqa: E402

CACHE_MODELS = int(os.environ.get("AWM_CACHE_MODELS", "16"))


def main(manifest_path: str, out_path: str) -> None:
    manifest = json.load(open(manifest_path))
    models = manifest["models"]
    pairs = sorted(manifest["pairs"], key=lambda p: (p["model_a"], p["model_b"]))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cache: "collections.OrderedDict[str, dict]" = collections.OrderedDict()

    def get(mid):
        if mid in cache:
            cache.move_to_end(mid)
            return cache[mid]
        data = load_model_data_lazy(models[mid])
        cache[mid] = data
        while len(cache) > CACHE_MODELS:
            cache.popitem(last=False)
            gc.collect()
        return data

    scores = {}
    t0 = time.time()
    for i, p in enumerate(pairs):
        a, b = get(p["model_a"]), get(p["model_b"])
        res = awm_similarity_from_cache(a, b, device)
        if "error" in res:
            print(f"  pair {p['pair_id']}: {res['error']} -> 0.0", flush=True)
            sim = 0.0
        else:
            sim = float(res["avg_qk"])
        scores[p["pair_id"]] = min(1.0, max(0.0, sim))
        print(f"  [{i + 1}/{len(pairs)}] {p['pair_id']} {scores[p['pair_id']]:.6f} ({time.time() - t0:.0f}s)",
              flush=True)
        if device == "cuda":
            torch.cuda.empty_cache()
    with open(out_path, "w") as f:
        json.dump(scores, f)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
