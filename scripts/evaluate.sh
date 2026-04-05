#!/bin/bash
# Evaluation script for AWM model fingerprinting.
#
# Computes classification metrics from pairwise similarity results.
# Reads from scoring/results.json, writes to scoring/scores.json.
#
# Usage:
#   bash scripts/evaluate.sh [results_file]
#   bash scripts/evaluate.sh /home/user/scoring/results.json

set -e

cd /home/user

RESULTS_FILE="${1:-/home/user/scoring/results.json}"

if [ ! -f "$RESULTS_FILE" ]; then
    echo "Error: Results file not found: $RESULTS_FILE"
    echo "Run scripts/method.sh first to generate results."
    exit 1
fi

echo "=== AWM Evaluation ==="
echo "Results file: $RESULTS_FILE"

python3 -c "
import sys
sys.path.insert(0, '/home/user')
from eval.evaluate import evaluate_pairs, load_results
import json

results = load_results('$RESULTS_FILE')
metrics = evaluate_pairs(results)

print(f'Number of pairs evaluated: {len(results)}')
print(f'Positive pairs: {metrics.get(\"n_positive_pairs\", 0)}')
print(f'Negative pairs: {metrics.get(\"n_negative_pairs\", 0)}')
print()
print(f'AUC: {metrics.get(\"auc\", 0):.4f}')
print(f'pAUC (FPR<0.05): {metrics.get(\"pauc\", 0):.4f}')
print(f'TPR@1%FPR: {metrics.get(\"tpr_at_1pct_fpr\", 0):.4f}')
print(f'Avg |Z|: {metrics.get(\"avg_z_score\", 0):.4f}')
print(f'Avg positive sim: {metrics.get(\"avg_positive_similarity\", 0):.4f}')
print(f'Avg negative sim: {metrics.get(\"avg_negative_similarity\", 0):.4f}')

# Write scores.json
import numpy as np

def compute_separation_gap(positive_sims, negative_sims):
    return float(np.mean(positive_sims) - np.mean(negative_sims))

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
                    'avg_similarity_positive': metrics.get('avg_positive_similarity', 0.0),
                    'avg_similarity_negative': metrics.get('avg_negative_similarity', 0.0),
                    'separation_gap': compute_separation_gap(
                        metrics.get('positive_similarities', []),
                        metrics.get('negative_similarities', [])
                    ),
                }
            }
        }
    }
}

scores_path = '/home/user/scoring/scores.json'
with open(scores_path, 'w') as f:
    json.dump(scores, f, indent=2)
print(f'\\nScores written to {scores_path}')
"
