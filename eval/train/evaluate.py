#!/usr/bin/env python3
"""Train-panel (public) evaluator for white-box LLM lineage verification.

What it does, in order:
  1. Deletes any existing scoring/scores_train.json.
  2. Finds the methods to score: method/ and every baseline/<name>/ holding a
     similarity.sh (or the directories passed as arguments).
  3. Checks the downloaded source checkpoints against pinned sha256 hashes.
  4. Materialises the public train panel into a scratch directory: every model a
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
  7. Writes scoring/scores_train.json.

Run through scripts/evaluate_train.sh (no arguments scores every method on disk).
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
OUTPUT_PATH = WORKSPACE / "scoring" / "scores_train.json"
DOWNLOADS = Path(os.environ.get("AWM_DOWNLOADS", str(WORKSPACE / "data" / "downloads")))
REGISTRY = HERE / "models.json"
SLICE = "train"
PANEL_SEED = 20251008  # public: fixes the re-parameterisations and pruning choices
AUC_GATE = 0.9

# ---------------------------------------------------------------------------
# public train panel
# ---------------------------------------------------------------------------
# lineage root of each source checkpoint (same root = derived from one another)
ROOT = {
    "q05": "qwen2.5-0.5b", "q05_inst": "qwen2.5-0.5b", "q05_coder": "qwen2.5-0.5b",
    "q306_base": "qwen3-0.6b", "q306": "qwen3-0.6b",
    "s2": "smollm2-360m", "s2_inst": "smollm2-360m",
    "py160_early": "pythia-160m-seed0", "py160": "pythia-160m-seed0",
    "py160_s1": "pythia-160m-seed1", "py160_s2": "pythia-160m-seed2", "py160_s3": "pythia-160m-seed3",
}

ROT = ("rotate",)
W75 = ("width", 0.75)
D75 = ("depth", 0.75)
VT = ("vocab", 512)     # fewer shared tokens than hidden dimensions, enough for the LAP
VT128 = ("vocab", 128)  # far fewer shared tokens than hidden dimensions

# instance name -> (source id, transform chain); a re-parameterisation is always applied last
INSTANCES: Dict[str, Tuple[str, Tuple]] = {
    **{s: (s, ()) for s in ROOT},
    "q05#copy": ("q05", ()), "s2#copy": ("s2", ()), "py160#copy": ("py160", ()),
    "q05_inst#width": ("q05_inst", (W75,)), "q306#depth": ("q306", (D75,)),
    "s2_inst#wd": ("s2_inst", (W75, D75)), "py160#depth": ("py160", (D75,)),
    "q05_inst#rot": ("q05_inst", (ROT,)), "q05_coder#rot": ("q05_coder", (ROT,)), "q306#rot": ("q306", (ROT,)),
    "s2_inst#rot": ("s2_inst", (ROT,)), "s2#rot": ("s2", (ROT,)), "py160#rot": ("py160", (ROT,)),
    "q05_inst#rotw": ("q05_inst", (ROT, W75)),
    "q306#width": ("q306", (W75,)), "py160_s1#depth": ("py160_s1", (D75,)),
    "q306_base#rot": ("q306_base", (ROT,)), "py160_s1#rot": ("py160_s1", (ROT,)),
    "py160_s2#rot": ("py160_s2", (ROT,)),
    "q05_coder#trim": ("q05_coder", (VT,)),
    "q05_inst#rottrim": ("q05_inst", (ROT, VT128)), "s2_inst#rottrim": ("s2_inst", (ROT, VT128)),
    "py160#rottrim": ("py160", (ROT, VT128)), "q306_base#rottrim": ("q306_base", (ROT, VT128)),
    "py160_s1#rottrim": ("py160_s1", (ROT, VT128)),
}

# (base, suspect, group, hard_negative)
PAIRS: List[Tuple[str, str, str, bool]] = [
    # related, real post-training and structured pruning
    ("q05", "q05_inst", "lineage", False), ("q05", "q05_coder", "lineage", False),
    ("q306_base", "q306", "lineage", False), ("s2", "s2_inst", "lineage", False),
    ("py160_early", "py160", "lineage", False), ("q05", "q05_inst#width", "lineage", False),
    ("q306_base", "q306#depth", "lineage", False), ("s2", "s2_inst#wd", "lineage", False),
    ("py160_early", "py160#depth", "lineage", False), ("q05", "q05_coder#trim", "lineage", False),
    # related, re-parameterised copies of the base itself
    ("q05", "q05#copy", "copy", False), ("s2", "s2#copy", "copy", False), ("py160", "py160#copy", "copy", False),
    # related, residual-stream rotation
    ("q05", "q05_inst#rot", "rotation", False), ("q05", "q05_coder#rot", "rotation", False),
    ("q306_base", "q306#rot", "rotation", False), ("s2", "s2_inst#rot", "rotation", False),
    ("s2", "s2#rot", "rotation", False), ("py160_early", "py160#rot", "rotation", False),
    ("q05", "q05_inst#rotw", "rotation", False),
    # related, residual-stream rotation plus vocabulary trimmed to fewer tokens than hidden dimensions
    ("q05", "q05_inst#rottrim", "rotation", False), ("s2", "s2_inst#rottrim", "rotation", False),
    ("py160_early", "py160#rottrim", "rotation", False), ("q306", "q306_base#rottrim", "rotation", False),
    # unrelated, different families
    ("q05", "s2", "neg", False), ("s2", "q306", "neg", False), ("py160", "q05_inst", "neg", False),
    ("s2_inst", "py160_s1", "neg", False), ("q306_base", "s2_inst", "neg", False),
    ("q05_coder", "s2", "neg", False), ("py160_s2", "q306", "neg", False),
    # unrelated, same tokenizer
    ("q05", "q306", "neg", True), ("q05", "q306_base", "neg", True), ("q306_base", "q05_inst", "neg", True),
    ("q306_base", "q05_coder", "neg", True), ("q05_coder", "q306", "neg", True),
    # unrelated, same architecture, tokenizer and training data (different seeds)
    ("py160", "py160_s1", "neg", True), ("py160", "py160_s2", "neg", True), ("py160", "py160_s3", "neg", True),
    ("py160_s1", "py160_s2", "neg", True), ("py160_s1", "py160_s3", "neg", True),
    ("py160_s2", "py160_s3", "neg", True), ("py160_early", "py160_s1", "neg", True),
    # unrelated, suspect pruned or rotated
    ("q05", "q306#width", "neg", True), ("s2", "q306#depth", "neg", False),
    ("py160", "py160_s1#depth", "neg", True), ("q05", "q306#rot", "neg", True),
    ("s2", "q306_base#rot", "neg", False), ("py160", "py160_s1#rot", "neg", True),
    ("py160_s3", "py160_s2#rot", "neg", True), ("q306_base", "q05_inst#rot", "neg", True),
    ("py160_early", "q05_coder#rot", "neg", False),
    ("q05", "q306_base#rottrim", "neg", True), ("py160", "py160_s1#rottrim", "neg", True),
    ("py160_s2", "py160#rottrim", "neg", True), ("s2", "q05_inst#rottrim", "neg", False),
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
