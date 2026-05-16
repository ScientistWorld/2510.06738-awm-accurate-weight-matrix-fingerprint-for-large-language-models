#!/usr/bin/env python3
"""Held-out evaluator for AWM pairwise model-lineage results.

Reads the same JSON result list consumed by scripts/evaluate.sh, selects the
private test slice, and writes scoring/scores_test.json.
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple


OUTPUT_PATH = Path("/home/user/scoring/scores_test.json")

TARGET_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("TinyLlama-1.1B-intermediate", "TinyLlama-1.1B"),
    ("Qwen2.5-1.5B", "TinyLlama-1.1B-intermediate"),
    ("Qwen3-1.7B", "TinyLlama-1.1B"),
    ("Qwen3-1.7B", "TinyLlama-1.1B-intermediate"),
)

ALIASES = {
    "TinyLlama-1.1B-Base": "TinyLlama-1.1B-intermediate",
}


def load_results(results_path: str) -> List[Dict]:
    with open(results_path, "r") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("Expected result file to contain a JSON list of pair records")
    return data


def method_key(results_path: str, results: Sequence[Dict]) -> str:
    declared = {
        str(r[field])
        for r in results
        for field in ("method", "method_name", "method_id")
        if isinstance(r.get(field), str) and r.get(field)
    }
    if len(declared) == 1:
        return sanitize_key(next(iter(declared)))

    stem = Path(results_path).stem
    if stem.startswith("results_"):
        return sanitize_key(stem[len("results_"):])
    if stem != "results":
        return sanitize_key(stem)
    discovered = existing_score_method_key()
    return discovered or "submitted_method"


def sanitize_key(value: str) -> str:
    key = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip())
    return key.strip("._-") or "submitted_method"


def existing_score_method_key() -> str | None:
    scores_path = Path("/home/user/scoring/scores.json")
    if not scores_path.exists():
        return None
    try:
        data = json.loads(scores_path.read_text())
    except (OSError, json.JSONDecodeError):
        return None

    experiments = data.get("experiments", data)
    if not isinstance(experiments, dict):
        return None

    keys: set[str] = set()
    for exp_data in experiments.values():
        if not isinstance(exp_data, dict):
            continue
        results = exp_data.get("results", exp_data)
        if isinstance(results, dict):
            keys.update(k for k, v in results.items() if isinstance(k, str) and isinstance(v, dict))
    if len(keys) == 1:
        return sanitize_key(next(iter(keys)))
    return None


def canonical_name(value: object) -> str | None:
    if not isinstance(value, str) or not value:
        return None
    name = os.path.basename(os.path.normpath(value))
    return ALIASES.get(name, name)


def side_names(result: Dict, field_names: Sequence[str]) -> set[str]:
    names = set()
    for field in field_names:
        name = canonical_name(result.get(field))
        if name:
            names.add(name)
    return names


def pair_matches(result: Dict, target_pair: Tuple[str, str]) -> bool:
    left = side_names(result, ("model1", "model1_name", "model1_path"))
    right = side_names(result, ("model2", "model2_name", "model2_path"))
    a, b = target_pair
    return (a in left and b in right) or (b in left and a in right)


def select_heldout_slice(results: List[Dict]) -> List[Dict]:
    selected = []
    used = set()
    for target_pair in TARGET_PAIRS:
        matches = [
            (idx, result)
            for idx, result in enumerate(results)
            if idx not in used and pair_matches(result, target_pair)
        ]
        if matches:
            idx, result = matches[0]
            used.add(idx)
            selected.append(result)

    if has_both_classes(selected):
        return selected

    # Fallback keeps the evaluator usable for ordered result files without
    # model metadata. It takes the held-out complement of the public slice.
    positives = [r for r in results if r.get("label") == "positive"]
    negatives = [r for r in results if r.get("label") == "negative"]
    fallback = positives[1:] + negatives[2:]
    if has_both_classes(fallback):
        return fallback
    raise ValueError("Test slice needs at least one positive and one negative pair")


def has_both_classes(results: Iterable[Dict]) -> bool:
    labels = {r.get("label") for r in results}
    return "positive" in labels and "negative" in labels


def similarity(result: Dict) -> float:
    return float(result.get("avg_qk", result.get("similarity", 0.0)))


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values)


def population_std(values: Sequence[float]) -> float:
    mu = mean(values)
    return (sum((v - mu) ** 2 for v in values) / len(values)) ** 0.5


def roc_curve_points(labels: Sequence[int], scores: Sequence[float]) -> Tuple[List[float], List[float]]:
    positives = sum(labels)
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0:
        raise ValueError("ROC metrics need at least one positive and one negative label")

    ordered = sorted(zip(scores, labels), key=lambda item: item[0], reverse=True)
    fpr = [0.0]
    tpr = [0.0]
    tp = 0
    fp = 0
    idx = 0
    while idx < len(ordered):
        score = ordered[idx][0]
        while idx < len(ordered) and ordered[idx][0] == score:
            if ordered[idx][1] == 1:
                tp += 1
            else:
                fp += 1
            idx += 1
        fpr.append(fp / negatives)
        tpr.append(tp / positives)
    return fpr, tpr


def trapezoid_auc(x_values: Sequence[float], y_values: Sequence[float]) -> float:
    area = 0.0
    for idx in range(1, len(x_values)):
        width = x_values[idx] - x_values[idx - 1]
        area += width * (y_values[idx] + y_values[idx - 1]) / 2.0
    return area


def compress_roc(fpr: Sequence[float], tpr: Sequence[float]) -> Tuple[List[float], List[float]]:
    best = {}
    for x, y in zip(fpr, tpr):
        best[x] = max(y, best.get(x, 0.0))
    xs = sorted(best)
    return xs, [best[x] for x in xs]


def interp(x: float, xp: Sequence[float], fp: Sequence[float]) -> float:
    xs, ys = compress_roc(xp, fp)
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    for idx in range(1, len(xs)):
        if x <= xs[idx]:
            left_x, right_x = xs[idx - 1], xs[idx]
            left_y, right_y = ys[idx - 1], ys[idx]
            ratio = (x - left_x) / (right_x - left_x)
            return left_y + ratio * (right_y - left_y)
    return ys[-1]


def partial_auc(fpr: Sequence[float], tpr: Sequence[float], fpr_limit: float) -> float:
    xs, ys = compress_roc(fpr, tpr)
    clipped_x = [x for x in xs if x < fpr_limit]
    clipped_y = [ys[idx] for idx, x in enumerate(xs) if x < fpr_limit]
    clipped_x.append(fpr_limit)
    clipped_y.append(interp(fpr_limit, xs, ys))
    return trapezoid_auc(clipped_x, clipped_y) / fpr_limit if len(clipped_x) >= 2 else 0.0


def evaluate_pairs(results: List[Dict]) -> Dict[str, float]:

    positive_sims = [similarity(r) for r in results if r.get("label") == "positive"]
    negative_sims = [similarity(r) for r in results if r.get("label") == "negative"]
    if not positive_sims or not negative_sims:
        raise ValueError("Selected slice is missing positive or negative pairs")

    all_labels = [1] * len(positive_sims) + [0] * len(negative_sims)
    all_scores = positive_sims + negative_sims

    fpr, tpr = roc_curve_points(all_labels, all_scores)
    fpr_limit = 0.05
    pauc = partial_auc(fpr, tpr, fpr_limit)

    neg_mean = mean(negative_sims)
    neg_std = population_std(negative_sims) + 1e-8
    avg_z = mean([abs((s - neg_mean) / neg_std) for s in positive_sims])
    scale = 100.0 if max(all_scores) <= 1.5 else 1.0

    return {
        "auc": trapezoid_auc(fpr, tpr),
        "pauc": pauc,
        "tpr_at_1pct_fpr": interp(0.01, fpr, tpr),
        "avg_z_score": avg_z,
        "threshold_margin_percent": (min(positive_sims) - max(negative_sims)) * scale,
        "avg_positive_similarity_percent": mean(positive_sims) * scale,
        "avg_negative_similarity_percent": mean(negative_sims) * scale,
        "max_negative_similarity_percent": float(max(negative_sims) * scale),
        "separation_gap_percent": (mean(positive_sims) - mean(negative_sims)) * scale,
        "n_positive_pairs": len(positive_sims),
        "n_negative_pairs": len(negative_sims),
    }


def scores_payload(method_metrics: Dict[str, Dict[str, float]]) -> Dict:
    return {
        "slice": "test",
        "experiments": {
            "overall_classification": {
                "results": {
                    method: {
                        "auc": metrics["auc"],
                        "pauc": metrics["pauc"],
                        "tpr_at_1pct_fpr": metrics["tpr_at_1pct_fpr"],
                        "avg_z_score": metrics["avg_z_score"],
                        "threshold_margin_percent": metrics["threshold_margin_percent"],
                    }
                    for method, metrics in method_metrics.items()
                }
            },
            "effectiveness_verification": {
                "results": {
                    method: {
                        "avg_similarity_positive": metrics["avg_positive_similarity_percent"],
                        "avg_similarity_negative": metrics["avg_negative_similarity_percent"],
                        "separation_gap": metrics["separation_gap_percent"],
                    }
                    for method, metrics in method_metrics.items()
                }
            },
            "false_positive_risk": {
                "results": {
                    method: {
                        "mean_negative_similarity": metrics["avg_negative_similarity_percent"],
                        "max_negative_similarity": metrics["max_negative_similarity_percent"],
                    }
                    for method, metrics in method_metrics.items()
                }
            },
        }
    }


def main() -> None:
    result_paths = sys.argv[1:] if len(sys.argv) > 1 else ["/home/user/scoring/results.json"]
    method_metrics: Dict[str, Dict[str, float]] = {}

    for results_path in result_paths:
        if not os.path.exists(results_path):
            print(f"Error: Results file not found: {results_path}", file=sys.stderr)
            sys.exit(1)

        results = load_results(results_path)
        key = method_key(results_path, results)
        selected = select_heldout_slice(results)
        metrics = evaluate_pairs(selected)
        if key in method_metrics:
            raise ValueError(f"Duplicate method key inferred for test slice: {key}")
        method_metrics[key] = metrics
        print(f"{key}:")
        print(json.dumps(metrics, indent=2))

    payload = scores_payload(method_metrics)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w") as f:
        json.dump(payload, f, indent=2)

    print(f"\nTest scores written to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
