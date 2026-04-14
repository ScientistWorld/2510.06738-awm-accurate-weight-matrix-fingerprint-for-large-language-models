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

    # Compute metrics using the same logic as AWM
    import numpy as np
    from sklearn.metrics import roc_curve, auc

    all_labels = [1] * len(positive_sims) + [0] * len(negative_sims)
    all_scores = positive_sims + negative_sims

    fpr, tpr, thresholds = roc_curve(all_labels, all_scores)
    roc_auc = auc(fpr, tpr)

    # Normalized pAUC for FPR < 0.05. The paper reports pAUC on a [0, 1]
    # scale, so integrate the ROC curve through the limit and divide by 0.05.
    fpr_limit = 0.05
    interp_tpr_at_limit = float(np.interp(fpr_limit, fpr, tpr))
    fpr_clip = np.concatenate([fpr[fpr < fpr_limit], [fpr_limit]])
    tpr_clip = np.concatenate([tpr[fpr < fpr_limit], [interp_tpr_at_limit]])
    pauc = float(auc(fpr_clip, tpr_clip) / fpr_limit) if len(fpr_clip) >= 2 else 0.0

    # TPR at 1% FPR
    tpr_at_1pct = float(np.interp(0.01, fpr, tpr))

    # Z-scores
    neg_mean = float(np.mean(negative_sims))
    neg_std = float(np.std(negative_sims)) + 1e-8
    z_scores = [(s - neg_mean) / neg_std for s in positive_sims]
    avg_z = float(np.mean(np.abs(z_scores)))

    scale = 100.0 if max(all_scores) <= 1.5 else 1.0

    return {
        'auc': float(roc_auc),
        'pauc': float(pauc),
        'tpr_at_1pct_fpr': tpr_at_1pct,
        'avg_z_score': avg_z,
        'neg_mean': neg_mean,
        'neg_std': neg_std,
        'avg_positive_similarity': float(np.mean(positive_sims)),
        'avg_negative_similarity': float(np.mean(negative_sims)),
        'avg_positive_similarity_percent': float(np.mean(positive_sims) * scale),
        'avg_negative_similarity_percent': float(np.mean(negative_sims) * scale),
        'max_negative_similarity_percent': float(max(negative_sims) * scale) if negative_sims else 0.0,
        'separation_gap_percent': float((np.mean(positive_sims) - np.mean(negative_sims)) * scale),
        'n_positive_pairs': len(positive_sims),
        'n_negative_pairs': len(negative_sims),
        'positive_similarities': [float(s) for s in positive_sims],
        'negative_similarities': [float(s) for s in negative_sims],
    }


def compute_separation_gap(positive_sims: List[float], negative_sims: List[float]) -> float:
    """Compute separation gap between positive and negative distributions."""
    import numpy as np
    return float(np.mean(positive_sims) - np.mean(negative_sims))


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
    metrics = evaluate_pairs(results)

    # Output raw metrics
    print(json.dumps(metrics, indent=2))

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

    with open(scores_path, 'w') as f:
        json.dump(scores, f, indent=2)

    print(f"\nScores written to {scores_path}")


if __name__ == '__main__':
    main()
