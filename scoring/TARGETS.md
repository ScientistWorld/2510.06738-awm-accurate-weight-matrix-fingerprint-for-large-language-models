# Evaluation Targets

## Primary: classification_accuracy
Discriminating related (derived) from unrelated (independent) LLM model pairs.

- **Metric**: AUC (higher is better), range [0, 1]
- **Metric**: normalized pAUC at FPR < 0.05 (higher is better), range [0, 1]
- **Metric**: TPR@1%FPR (higher is better), range [0, 1]
- **Evaluation**: Compute ROC curve from similarity scores of positive and negative pairs; report AUC, pAUC, TPR at 1% FPR

## Primary: separation_margin
How well-separated positive and negative similarity distributions are.

- **Metric**: |Z| score (higher is better), average of |(positive_sim - neg_mean) / neg_std| across positive pairs
- **Evaluation**: Compute mean and std of negative pair similarities; for each positive pair, compute Z-score; average absolute values

## Constraint: false_positive_rate
Independent model pairs must not be misclassified as related.

- **Metric**: Mean similarity of independent (negative) model pairs (lower is better)
- **Metric**: Max similarity of independent model pairs (lower is better)
- **Evaluation**: On 90 independent model pairs, compute pairwise similarities; lower values indicate lower false positive risk

## Constraint: manipulation_robustness
Intentional weight-space changes that should preserve lineage evidence must not hide a derived model.

- **Metric**: Detection rate across manipulated model pairs (higher is better), range [0, 1]
- **Metric**: Minimum manipulated-pair similarity (higher is better)
- **Evaluation**: Apply fixed parameter manipulations to a base checkpoint, compute similarity to the original checkpoint, and count detections above the configured similarity threshold
