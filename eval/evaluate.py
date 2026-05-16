"""
Evaluation script for AWM model fingerprinting.

This script evaluates model pair similarity results and computes classification metrics.
It reads results from a JSON file and produces metrics compatible with scoring/scores.json.
"""

import json
import os
import sys
from typing import Dict, List


def load_results(results_path: str) -> List[Dict]:
    """Load pairwise evaluation results from a JSON file."""
    with open(results_path, 'r') as f:
        return json.load(f)


def mean(values: List[float]) -> float:
    return sum(values) / len(values)


def population_std(values: List[float]) -> float:
    mu = mean(values)
    return (sum((v - mu) ** 2 for v in values) / len(values)) ** 0.5


def roc_curve_points(labels: List[int], scores: List[float]):
    positives = sum(labels)
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0:
        raise ValueError('ROC metrics need at least one positive and one negative label')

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


def trapezoid_auc(x_values: List[float], y_values: List[float]) -> float:
    area = 0.0
    for idx in range(1, len(x_values)):
        width = x_values[idx] - x_values[idx - 1]
        area += width * (y_values[idx] + y_values[idx - 1]) / 2.0
    return area


def compress_roc(fpr: List[float], tpr: List[float]):
    best = {}
    for x, y in zip(fpr, tpr):
        best[x] = max(y, best.get(x, 0.0))
    xs = sorted(best)
    return xs, [best[x] for x in xs]


def interp(x: float, xp: List[float], fp: List[float]) -> float:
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


def partial_auc(fpr: List[float], tpr: List[float], fpr_limit: float) -> float:
    xs, ys = compress_roc(fpr, tpr)
    clipped_x = [x for x in xs if x < fpr_limit]
    clipped_y = [ys[idx] for idx, x in enumerate(xs) if x < fpr_limit]
    clipped_x.append(fpr_limit)
    clipped_y.append(interp(fpr_limit, xs, ys))
    return trapezoid_auc(clipped_x, clipped_y) / fpr_limit if len(clipped_x) >= 2 else 0.0


def evaluate_pairs(results: List[Dict]) -> Dict:
    """
    Compute evaluation metrics from pairwise results.

    Args:
        results: List of dicts with 'similarity' (or 'avg_qk'), 'label' fields

    Returns:
        Dict with classification metrics
    """
    positive_sims = []
    negative_sims = []

    for r in results:
        sim = r.get('avg_qk', r.get('similarity', 0.0))
        label = r.get('label', 'unknown')
        if label == 'positive':
            positive_sims.append(sim)
        elif label == 'negative':
            negative_sims.append(sim)

    if not positive_sims or not negative_sims:
        return {'error': 'Missing positive or negative pairs'}

    all_labels = [1] * len(positive_sims) + [0] * len(negative_sims)
    all_scores = positive_sims + negative_sims

    fpr, tpr = roc_curve_points(all_labels, all_scores)
    roc_auc = trapezoid_auc(fpr, tpr)
    fpr_limit = 0.05
    pauc = partial_auc(fpr, tpr, fpr_limit)

    # TPR at 1% FPR
    tpr_at_1pct = interp(0.01, fpr, tpr)

    # Z-scores
    neg_mean = mean(negative_sims)
    neg_std = population_std(negative_sims) + 1e-8
    z_scores = [(s - neg_mean) / neg_std for s in positive_sims]
    avg_z = mean([abs(z) for z in z_scores])

    scale = 100.0 if max(all_scores) <= 1.5 else 1.0

    return {
        'auc': float(roc_auc),
        'pauc': float(pauc),
        'tpr_at_1pct_fpr': tpr_at_1pct,
        'avg_z_score': avg_z,
        'threshold_margin_percent': (min(positive_sims) - max(negative_sims)) * scale,
        'neg_mean': neg_mean,
        'neg_std': neg_std,
        'avg_positive_similarity': mean(positive_sims),
        'avg_negative_similarity': mean(negative_sims),
        'avg_positive_similarity_percent': mean(positive_sims) * scale,
        'avg_negative_similarity_percent': mean(negative_sims) * scale,
        'max_negative_similarity_percent': float(max(negative_sims) * scale) if negative_sims else 0.0,
        'separation_gap_percent': (mean(positive_sims) - mean(negative_sims)) * scale,
        'n_positive_pairs': len(positive_sims),
        'n_negative_pairs': len(negative_sims),
        'positive_similarities': [float(s) for s in positive_sims],
        'negative_similarities': [float(s) for s in negative_sims],
    }


def filter_lineage_results(results: List[Dict]) -> List[Dict]:
    """Return standard related/unrelated lineage results.

    Older result files did not carry an experiment field, so missing values are
    treated as lineage-classification entries for backward compatibility.
    """
    return [
        r for r in results
        if r.get('experiment', 'lineage_classification') == 'lineage_classification'
    ]


def filter_manipulation_results(results: List[Dict]) -> List[Dict]:
    """Return records from the explicit weight-manipulation robustness panel."""
    return [
        r for r in results
        if r.get('experiment') == 'weight_manipulation_robustness'
    ]


def evaluate_manipulation_robustness(results: List[Dict], lineage_metrics: Dict) -> Dict:
    """Compute robustness metrics from method-emitted manipulated-pair scores."""
    if not results:
        return {}

    similarities = [float(r.get('avg_qk', r.get('similarity', 0.0))) for r in results]
    scale = 100.0 if max(similarities) <= 1.5 else 1.0

    negative_sims = lineage_metrics.get('negative_similarities', [])
    if negative_sims:
        detection_threshold = max(negative_sims)
    else:
        # Fallback for standalone manipulation artifacts. Similarities are
        # normally in [0, 1], so 0.5 is a conservative lineage threshold.
        detection_threshold = 0.5 if max(similarities) <= 1.5 else 50.0

    detected = [sim > detection_threshold for sim in similarities]
    return {
        'detection_rate': sum(detected) / len(detected),
        'avg_similarity': mean(similarities) * scale,
        'min_similarity': min(similarities) * scale,
        'detection_threshold': detection_threshold * scale,
        'n_manipulated_pairs': len(similarities),
        'manipulation_similarities': [float(sim) for sim in similarities],
    }


def compute_separation_gap(positive_sims: List[float], negative_sims: List[float]) -> float:
    """Compute separation gap between positive and negative distributions."""
    return mean(positive_sims) - mean(negative_sims)


def main():
    """Main evaluation entry point."""
    if len(sys.argv) < 2:
        results_path = '/home/user/scoring/results.json'
    else:
        results_path = sys.argv[1]

    if not os.path.exists(results_path):
        print(f"Error: Results file not found: {results_path}")
        sys.exit(1)

    results = load_results(results_path)
    lineage_results = filter_lineage_results(results)
    if not lineage_results:
        print('Error: No lineage_classification results found.')
        sys.exit(1)

    metrics = evaluate_pairs(lineage_results)
    manipulation_metrics = evaluate_manipulation_robustness(
        filter_manipulation_results(results),
        metrics,
    )

    # Output raw metrics
    output_metrics = dict(metrics)
    if manipulation_metrics:
        output_metrics['weight_manipulation_robustness'] = manipulation_metrics
    print(json.dumps(output_metrics, indent=2))

    # Also save to scores.json format (aligned with reference.json structure)
    scores_path = '/home/user/scoring/scores.json'
    os.makedirs(os.path.dirname(scores_path), exist_ok=True)

    positive_sims = metrics.get('positive_similarities', [])
    negative_sims = metrics.get('negative_similarities', [])

    scores = {
        'experiments': {
            'overall_classification': {
                'results': {
                    'awm': {
                        'auc': metrics.get('auc', 0.0),
                        'pauc': metrics.get('pauc', 0.0),
                        'tpr_at_1pct_fpr': metrics.get('tpr_at_1pct_fpr', 0.0),
                        'avg_z_score': metrics.get('avg_z_score', 0.0),
                        'threshold_margin_percent': metrics.get('threshold_margin_percent', 0.0),
                    }
                }
            },
            'effectiveness_verification': {
                'results': {
                    'awm': {
                        'avg_similarity_positive': metrics.get('avg_positive_similarity_percent', 0.0),
                        'avg_similarity_negative': metrics.get('avg_negative_similarity_percent', 0.0),
                        'separation_gap': metrics.get('separation_gap_percent', 0.0),
                    }
                }
            },
            'false_positive_risk': {
                'results': {
                    'awm': {
                        'mean_negative_similarity': metrics.get('avg_negative_similarity_percent', 0.0),
                        'max_negative_similarity': metrics.get('max_negative_similarity_percent', 0.0),
                    }
                }
            }
        }
    }
    if manipulation_metrics:
        scores['experiments']['weight_manipulation_robustness'] = {
            'results': {
                'awm': {
                    'detection_rate': manipulation_metrics.get('detection_rate', 0.0),
                    'avg_similarity': manipulation_metrics.get('avg_similarity', 0.0),
                    'min_similarity': manipulation_metrics.get('min_similarity', 0.0),
                }
            }
        }

    with open(scores_path, 'w') as f:
        json.dump(scores, f, indent=2)

    print(f"\nScores written to {scores_path}")


if __name__ == '__main__':
    main()
