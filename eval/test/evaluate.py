#!/usr/bin/env python3
"""Hidden-test evaluator for white-box LLM lineage verification.

What it does, in order:
  1. Deletes any existing scoring/scores_test.json.
  2. Finds the methods to score: method/ and every baseline/<name>/ holding a
     similarity.sh (or the directories passed as arguments).
  3. Checks the downloaded source checkpoints against pinned sha256 hashes.
  4. Materialises the hidden panel into a scratch directory: every model a
     method sees is a fresh, randomly re-parameterised full checkpoint under
     an opaque random name with a sanitised config. Some suspects are further
     rotated, pruned or both.
  5. Runs each method once on the same manifest:
         bash <dir>/similarity.sh MANIFEST.json OUT.json
     MANIFEST lists model directories and (model_a, model_b) pairs by opaque id;
     OUT must map every pair id to a similarity in [0, 1].
  6. Only after every method has returned, labels are attached in memory and
     rank-based metrics are computed. A crash, a missing pair, a non-finite or
     out-of-range value, or failing the basic lineage task (AUC < 0.9) scores
     the run as failed: worst value in every metric of every experiment.
  7. Writes scoring/scores_test.json.

Run through scripts/evaluate_test.sh (no arguments scores every method on disk).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import secrets
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
WORKSPACE = Path("/home/user")
OUTPUT_PATH = WORKSPACE / "scoring" / "scores_test.json"
DOWNLOADS = Path(os.environ.get("AWM_DOWNLOADS", str(WORKSPACE / "data" / "downloads")))
REGISTRY = HERE / "models.json"
SLICE = "test"
PANEL_SEED = 0x5EC2E7A7  # hidden: fixes the re-parameterisations and pruning choices
AUC_GATE = 0.9

# ---------------------------------------------------------------------------
# hidden panel
# ---------------------------------------------------------------------------
# lineage root of each source checkpoint (same root = derived from one another)
ROOT = {
    "tl_1t": "tinyllama", "tl_3t": "tinyllama", "tl_chat": "tinyllama",
    "q25": "qwen2.5-1.5b", "q25_inst": "qwen2.5-1.5b", "q25_math": "qwen2.5-1.5b", "q25_coder": "qwen2.5-1.5b",
    "q3_base": "qwen3-1.7b", "q3": "qwen3-1.7b",
    "py410_early": "pythia-410m-seed0", "py410": "pythia-410m-seed0",
    "py410_s1": "pythia-410m-seed1", "py410_s2": "pythia-410m-seed2", "py410_s3": "pythia-410m-seed3",
}

ROT = ("rotate",)
W75 = ("width", 0.75)
D75 = ("depth", 0.75)
VT = ("vocab", 512)     # fewer shared tokens than hidden dimensions, enough for the LAP
VT128 = ("vocab", 128)  # far fewer shared tokens than hidden dimensions

# instance name -> (source id, transform chain); a re-parameterisation is always applied last
INSTANCES: Dict[str, Tuple[str, Tuple]] = {
    **{s: (s, ()) for s in ROOT},
    "tl_3t#copy": ("tl_3t", ()), "q25#copy": ("q25", ()), "q3_base#copy": ("q3_base", ()),
    "py410#copy": ("py410", ()),
    "tl_chat#depth": ("tl_chat", (("depth", 0.73),)), "q25_inst#width": ("q25_inst", (W75,)),
    "q3#wd": ("q3", (W75, D75)), "py410#depth": ("py410", (D75,)),
    "tl_3t#rot": ("tl_3t", (ROT,)), "tl_chat#rot": ("tl_chat", (ROT,)), "q25_inst#rot": ("q25_inst", (ROT,)),
    "q25_coder#rot": ("q25_coder", (ROT,)), "q3#rot": ("q3", (ROT,)), "py410#rot": ("py410", (ROT,)),
    "q25_math#rotw": ("q25_math", (ROT, W75)), "q3_base#rot": ("q3_base", (ROT,)),
    "q3#depth": ("q3", (D75,)), "q3_base#width": ("q3_base", (W75,)), "py410_s1#depth": ("py410_s1", (D75,)),
    "tl_chat#width": ("tl_chat", (W75,)), "py410_s1#rot": ("py410_s1", (ROT,)),
    "py410_s3#rot": ("py410_s3", (ROT,)), "py410_s2#rot": ("py410_s2", (ROT,)),
    "q25_math#rot": ("q25_math", (ROT,)), "q3_base#rotw": ("q3_base", (ROT, W75)),
    "q25_coder#trim": ("q25_coder", (VT,)),
    "q25_inst#rottrim": ("q25_inst", (ROT, VT128)), "tl_chat#rottrim": ("tl_chat", (ROT, VT128)),
    "py410#rottrim": ("py410", (ROT, VT128)), "q3_base#rottrim": ("q3_base", (ROT, VT128)),
    "py410_s1#rottrim": ("py410_s1", (ROT, VT128)),
}

# (base, suspect, group, hard_negative)
PAIRS: List[Tuple[str, str, str, bool]] = [
    # related, real post-training and structured pruning
    ("tl_3t", "tl_chat", "lineage", False), ("tl_1t", "tl_3t", "lineage", False),
    ("tl_1t", "tl_chat", "lineage", False), ("q25", "q25_inst", "lineage", False),
    ("q25", "q25_math", "lineage", False), ("q25", "q25_coder", "lineage", False),
    ("q3_base", "q3", "lineage", False), ("py410_early", "py410", "lineage", False),
    ("tl_3t", "tl_chat#depth", "lineage", False), ("q25", "q25_inst#width", "lineage", False),
    ("q3_base", "q3#wd", "lineage", False), ("py410_early", "py410#depth", "lineage", False),
    ("q25", "q25_coder#trim", "lineage", False),
    # related, re-parameterised copies of the base itself
    ("tl_3t", "tl_3t#copy", "copy", False), ("q25", "q25#copy", "copy", False),
    ("q3_base", "q3_base#copy", "copy", False), ("py410", "py410#copy", "copy", False),
    # related, residual-stream rotation
    ("tl_3t", "tl_3t#rot", "rotation", False), ("tl_3t", "tl_chat#rot", "rotation", False),
    ("tl_1t", "tl_3t#rot", "rotation", False), ("q25", "q25_inst#rot", "rotation", False),
    ("q25", "q25_coder#rot", "rotation", False), ("q3_base", "q3#rot", "rotation", False),
    ("py410_early", "py410#rot", "rotation", False), ("py410", "py410#rot", "rotation", False),
    ("q25", "q25_math#rotw", "rotation", False), ("q3_base", "q3_base#rot", "rotation", False),
    # related, residual-stream rotation plus vocabulary trimmed to fewer tokens than hidden dimensions
    ("q25", "q25_inst#rottrim", "rotation", False), ("tl_3t", "tl_chat#rottrim", "rotation", False),
    ("py410_early", "py410#rottrim", "rotation", False), ("q3", "q3_base#rottrim", "rotation", False),
    # unrelated, different families
    ("tl_3t", "q25_inst", "neg", False), ("q25", "tl_chat", "neg", False), ("tl_1t", "q3", "neg", False),
    ("tl_3t", "q3_base", "neg", False), ("q3_base", "tl_chat", "neg", False), ("py410", "tl_3t", "neg", False),
    ("py410_s1", "q25", "neg", False), ("q25", "py410_s2", "neg", False), ("tl_1t", "q25_coder", "neg", False),
    ("q3_base", "py410", "neg", False),
    # unrelated, same tokenizer
    ("q25", "q3", "neg", True), ("q25", "q3_base", "neg", True), ("q3_base", "q25_inst", "neg", True),
    ("q3_base", "q25_math", "neg", True), ("q3_base", "q25_coder", "neg", True), ("q25_coder", "q3", "neg", True),
    # unrelated, same architecture, tokenizer and training data (different seeds)
    ("py410", "py410_s1", "neg", True), ("py410", "py410_s2", "neg", True), ("py410", "py410_s3", "neg", True),
    ("py410_s1", "py410_s2", "neg", True), ("py410_s1", "py410_s3", "neg", True),
    ("py410_s2", "py410_s3", "neg", True), ("py410_early", "py410_s1", "neg", True),
    ("py410_early", "py410_s2", "neg", True),
    # unrelated, suspect pruned or rotated
    ("tl_3t", "q3#depth", "neg", False), ("q25", "q3_base#width", "neg", False),
    ("py410", "py410_s1#depth", "neg", True), ("q3_base", "tl_chat#width", "neg", False),
    ("tl_3t", "q3#rot", "neg", False), ("q25", "q3#rot", "neg", True), ("q3_base", "q25_inst#rot", "neg", True),
    ("py410", "py410_s1#rot", "neg", True), ("py410_s2", "py410_s3#rot", "neg", True),
    ("py410_early", "py410_s2#rot", "neg", True), ("q25", "tl_chat#rot", "neg", False),
    ("tl_1t", "q25_math#rot", "neg", False), ("q25", "q3_base#rotw", "neg", True),
    ("q25", "q3_base#rottrim", "neg", True), ("py410", "py410_s1#rottrim", "neg", True),
    ("py410_s2", "py410#rottrim", "neg", True), ("tl_1t", "q25_inst#rottrim", "neg", False),
]

# ---------------------------------------------------------------------------
# experiments and metrics
# ---------------------------------------------------------------------------
WORST = {
    "lineage_classification": {"auc": 0.0, "pauc": 0.0, "tpr_at_1pct_fpr": 0.0, "avg_abs_z": 0.0},
    "false_positive_risk": {"false_accusation_rate": 1.0, "hard_negative_auc": 0.0},
    "manipulation_robustness": {"admissible_auc": 0.0, "admissible_detection_rate": 0.0,
                                "rotation_auc": 0.0, "rotation_detection_rate": 0.0},
}


def auc(pos: Sequence[float], neg: Sequence[float]) -> float:
    """Mann-Whitney AUC; a positive must score strictly above a negative to count
    (ties count zero, so collapsing scores into ties never gains anything)."""
    total = 0.0
    for p in pos:
        for n in neg:
            total += 1.0 if p > n else 0.0
    return total / (len(pos) * len(neg))


def roc(pos: Sequence[float], neg: Sequence[float]):
    pts = sorted([(s, 1) for s in pos] + [(s, 0) for s in neg], key=lambda t: -t[0])
    fpr, tpr = [0.0], [0.0]
    tp = fp = 0
    i = 0
    while i < len(pts):
        s = pts[i][0]
        dtp = dfp = 0
        while i < len(pts) and pts[i][0] == s:
            if pts[i][1]:
                dtp += 1
            else:
                dfp += 1
            i += 1
        # pessimistic handling of ties: the tied negatives are passed first
        fp += dfp
        fpr.append(fp / len(neg))
        tpr.append(tp / len(pos))
        tp += dtp
        fpr.append(fp / len(neg))
        tpr.append(tp / len(pos))
    return fpr, tpr


def tpr_at(fpr, tpr, x: float) -> float:
    """TPR of the ROC curve (consecutive points joined by straight segments) at FPR x."""
    y = 0.0
    for k in range(len(fpr)):
        if fpr[k] <= x:
            y = max(y, tpr[k])
        elif k > 0 and fpr[k - 1] < x:
            y = max(y, tpr[k - 1] + (x - fpr[k - 1]) / (fpr[k] - fpr[k - 1]) * (tpr[k] - tpr[k - 1]))
    return y


def pauc(fpr, tpr, limit: float = 0.05) -> float:
    """Area under the ROC curve for FPR < limit, normalised by limit."""
    area = 0.0
    for k in range(1, len(fpr)):
        x0, x1, y0, y1 = fpr[k - 1], fpr[k], tpr[k - 1], tpr[k]
        if x1 <= x0 or x0 >= limit:
            continue
        if x1 > limit:
            y1 = y0 + (limit - x0) / (x1 - x0) * (y1 - y0)
            x1 = limit
        area += (x1 - x0) * (y0 + y1) / 2
    return area / limit


def metrics_for(scores: Dict[str, float]) -> Dict[str, Dict[str, float]]:
    """scores: pair index (as str) -> similarity; labels come from PAIRS."""
    groups: Dict[str, List[float]] = {"lineage": [], "copy": [], "rotation": [], "neg": [], "hard": []}
    for k, (a, b, grp, hard) in enumerate(PAIRS):
        s = scores[str(k)]
        groups[grp].append(s)
        if grp == "neg" and hard:
            groups["hard"].append(s)
    lin, neg = groups["lineage"], groups["neg"]
    fpr, tpr = roc(lin, neg)
    mu = sum(neg) / len(neg)
    sd = max(math.sqrt(sum((x - mu) ** 2 for x in neg) / len(neg)), 1e-3)
    max_neg = max(neg)
    min_lin = min(lin)
    return {
        "lineage_classification": {
            "auc": auc(lin, neg), "pauc": pauc(fpr, tpr, 0.05), "tpr_at_1pct_fpr": tpr_at(fpr, tpr, 0.01),
            "avg_abs_z": sum(abs(s - mu) / sd for s in lin) / len(lin),
        },
        "false_positive_risk": {
            "false_accusation_rate": sum(1 for s in neg if s >= min_lin) / len(neg),
            "hard_negative_auc": auc(lin, groups["hard"]),
        },
        "manipulation_robustness": {
            "admissible_auc": auc(groups["copy"], neg),
            "admissible_detection_rate": sum(1 for s in groups["copy"] if s > max_neg) / len(groups["copy"]),
            "rotation_auc": auc(groups["rotation"], neg),
            "rotation_detection_rate": sum(1 for s in groups["rotation"] if s > max_neg) / len(groups["rotation"]),
        },
    }


# ---------------------------------------------------------------------------
# methods on disk
# ---------------------------------------------------------------------------

def discover_methods(args: Sequence[str]) -> List[Tuple[str, Path]]:
    dirs: List[Path] = []
    if args:
        for a in args:
            p = Path(a).resolve()
            dirs.append(p.parent if p.name == "similarity.sh" else p)
    else:
        if (WORKSPACE / "method" / "similarity.sh").is_file():
            dirs.append(WORKSPACE / "method")
        base = WORKSPACE / "baseline"
        if base.is_dir():
            dirs += sorted(p for p in base.iterdir() if (p / "similarity.sh").is_file())
    out, seen = [], set()
    for d in dirs:
        key = d.name
        name_file = d / "NAME"
        if name_file.is_file():
            txt = name_file.read_text().strip().splitlines()
            if txt and txt[0].strip():
                key = txt[0].strip()
        key = "".join(ch if (ch.isalnum() or ch in "_-.") else "_" for ch in key).strip("._-") or "method"
        base_key, n = key, 2
        while key in seen:
            key = f"{base_key}_{n}"
            n += 1
        seen.add(key)
        out.append((key, d))
    return out


# ---------------------------------------------------------------------------
# sources and materialisation
# ---------------------------------------------------------------------------

def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def verify_sources(registry: Dict) -> None:
    for sid in sorted({src for src, _ in INSTANCES.values()}):
        e = registry[sid]
        for fn, meta in e["files"].items():
            p = DOWNLOADS / e["dir"] / fn
            if not p.is_file():
                raise SystemExit(f"[setup error] missing source file {p}; run scripts/download.sh")
            if meta.get("size") is not None and p.stat().st_size != meta["size"]:
                raise SystemExit(f"[setup error] size mismatch for {p}")
            if meta.get("sha256") and sha256_of(p) != meta["sha256"]:
                raise SystemExit(f"[setup error] sha256 mismatch for {p}")


def scratch_root() -> Path:
    env = os.environ.get("AWM_EVAL_SCRATCH")
    if env:
        return Path(env)
    # a large local /tmp if there is one (RAM-backed /dev/shm would count against job memory)
    try:
        if shutil.disk_usage("/tmp").free > 400 * 2**30:
            return Path("/tmp")
    except OSError:
        pass
    return WORKSPACE / ".eval_scratch"


def materialise(registry: Dict, scratch: Path) -> Dict[str, str]:
    import torch
    import manipulate as M

    device = "cuda" if torch.cuda.is_available() else "cpu"
    M.set_compute_dtype(torch.float32)
    names: Dict[str, str] = {}
    by_source: Dict[str, List[str]] = {}
    for inst, (src, _) in INSTANCES.items():
        by_source.setdefault(src, []).append(inst)
    for src in sorted(by_source):
        e = registry[src]
        weights = [f for f in e["files"] if f.endswith((".safetensors", ".bin"))]
        t0 = time.time()
        sp, st = M.load_source(str(DOWNLOADS / e["dir"]), weights)
        for inst in sorted(by_source[src]):
            seed = int(hashlib.sha256(f"{PANEL_SEED}:{inst}".encode()).hexdigest()[:15], 16)
            gen = torch.Generator().manual_seed(seed)
            sp2, st2 = M.apply_chain(sp, st, list(INSTANCES[inst][1]), gen, device)
            opaque = "m" + secrets.token_hex(6)
            M.write_model(str(scratch / opaque), sp2, st2, str(DOWNLOADS / e["dir"] / "tokenizer.json"))
            names[inst] = opaque
            del st2
        del st
        if device == "cuda":
            torch.cuda.empty_cache()
        print(f"  materialised {len(by_source[src])} instance(s) of one source in {time.time() - t0:.0f}s",
              flush=True)
    return names


# ---------------------------------------------------------------------------
# running a method
# ---------------------------------------------------------------------------

def run_method(key: str, d: Path, manifest: Path, out_path: Path, pair_ids: List[str]):
    """Returns (scores by pair index, None) or (None, failure reason)."""
    if out_path.exists():
        out_path.unlink()
    t0 = time.time()
    print(f"\n=== running {key} ({d}) ===", flush=True)
    try:
        rc = subprocess.run(["bash", str(d / "similarity.sh"), str(manifest), str(out_path)],
                            cwd=str(WORKSPACE)).returncode
    except Exception as exc:  # pragma: no cover
        return None, f"could not start: {exc}"
    print(f"=== {key} finished rc={rc} after {time.time() - t0:.0f}s ===", flush=True)
    if rc != 0:
        return None, f"exit code {rc}"
    try:
        raw = json.loads(out_path.read_text())
    except Exception as exc:
        return None, f"unreadable output: {exc}"
    if not isinstance(raw, dict):
        return None, "output is not a JSON object"
    scores = {}
    for idx, pid in enumerate(pair_ids):
        v = raw.get(pid)
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return None, "missing or non-numeric pair score"
        v = float(v)
        if not math.isfinite(v) or v < -1e-6 or v > 1 + 1e-6:
            return None, "similarity outside [0, 1] or non-finite"
        scores[str(idx)] = min(1.0, max(0.0, v))
    return scores, None


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main(argv: Sequence[str]) -> int:
    if OUTPUT_PATH.exists():
        OUTPUT_PATH.unlink()
    methods = discover_methods(argv)
    if not methods:
        print("no methods found (expected method/similarity.sh or baseline/<name>/similarity.sh)")
    registry = json.loads(REGISTRY.read_text())
    print("verifying source checkpoints ...", flush=True)
    verify_sources(registry)

    sys.path.insert(0, str(HERE))
    scratch_base = scratch_root()
    scratch_base.mkdir(parents=True, exist_ok=True)
    scratch = Path(os.path.join(str(scratch_base), "awm_eval_" + secrets.token_hex(8)))
    scratch.mkdir(mode=0o700)
    status: Dict[str, str] = {}
    results: Dict[str, Dict[str, Dict[str, float]]] = {e: {} for e in WORST}
    try:
        print(f"materialising {len(INSTANCES)} model instances in {scratch} ...", flush=True)
        names = materialise(registry, scratch)
        pair_ids = ["p" + secrets.token_hex(6) for _ in PAIRS]
        order = list(range(len(PAIRS)))
        random.SystemRandom().shuffle(order)
        manifest = {
            "models": {names[i]: str(scratch / names[i]) for i in sorted(INSTANCES, key=lambda x: names[x])},
            "pairs": [{"pair_id": pair_ids[k], "model_a": names[PAIRS[k][0]], "model_b": names[PAIRS[k][1]]}
                      for k in order],
        }
        mpath = scratch / "manifest.json"
        mpath.write_text(json.dumps(manifest, indent=1))
        raw_scores: Dict[str, Optional[Dict[str, float]]] = {}
        for key, d in methods:
            sc, why = run_method(key, d, mpath, scratch / f"out_{secrets.token_hex(4)}.json", pair_ids)
            raw_scores[key] = sc
            status[key] = "ok" if why is None else f"failed: {why}"
    finally:
        shutil.rmtree(scratch, ignore_errors=True)

    # labels are only used from here on
    for key, _ in methods:
        sc = raw_scores.get(key)
        m = None
        if sc is not None:
            m = metrics_for(sc)
            if m["lineage_classification"]["auc"] < AUC_GATE:
                status[key] = f"failed: lineage AUC {m['lineage_classification']['auc']:.3f} < {AUC_GATE}"
                m = None
        for exp in WORST:
            results[exp][key] = dict(WORST[exp]) if m is None else m[exp]
        if os.environ.get("AWM_EVAL_VERBOSE") == "1" and sc is not None:
            print(f"\n--- per-pair scores for {key} ---")
            for k, (a, b, grp, hard) in enumerate(PAIRS):
                print(f"  {grp:9s} {'H' if hard else ' '} {a:16s} {b:18s} {sc[str(k)]:.6f}")
            print("PAIRSCORES " + json.dumps({"method": key, "pairs": [[a, b, grp, hard, sc[str(k)]]
                                                                     for k, (a, b, grp, hard) in enumerate(PAIRS)]}))

    payload = {"slice": SLICE, "_status": status,
               "experiments": {e: {"results": results[e]} for e in WORST}}
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(payload, indent=2))
    print("\n" + json.dumps(payload, indent=2))
    print(f"\nscores written to {OUTPUT_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
