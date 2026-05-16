# Evaluation Targets

## Primary: classification_accuracy
Discriminating related (derived) from unrelated (independent) LLM model pairs.

- **Metric**: AUC (higher is better), range [0, 1]
- **Metric**: normalized pAUC at FPR < 0.05 (higher is better), range [0, 1]
- **Metric**: TPR@1%FPR (higher is better), range [0, 1]
- **Evaluation**: Compute ROC curve from similarity scores of positive and negative pairs; report AUC, pAUC, TPR at 1% FPR. These metrics are contextual in the current scaled split because rank ordering saturates.

## Primary: separation_margin
How well-separated positive and negative similarity distributions are.

- **Metric**: |Z| score (higher is better), average of |(positive_sim - neg_mean) / neg_std| across positive pairs
- **Metric**: threshold margin in similarity percentage points (higher is better), computed as least-related-pair similarity minus largest-unrelated-pair similarity
- **Evaluation**: Compute mean and std of negative pair similarities; for each positive pair, compute Z-score; average absolute values. The scored primary metric for the scaled split is threshold margin, because it stays sensitive when ROC metrics saturate and the negative-sample standard deviation is small.

## Constraint: false_positive_rate
Independent model pairs must not be misclassified as related.

- **Metric**: Mean similarity of independent (negative) model pairs (lower is better)
- **Metric**: Max similarity of independent model pairs (lower is better)
- **Evaluation**: Compute pairwise similarities for independent model pairs; lower values indicate lower false positive risk. The paper reports 90 independent pairs, while this gym's checked-in scaled reproduction uses the completed public-model panel documented in `PROGRESS.md`.

## Constraint: weight_manipulation_robustness
Related model pairs should remain detectable after admissible weight-space manipulations from the paper's threat model.

- **Metric**: Detection rate across manipulated related pairs (higher is better)
- **Metric**: Average manipulated-pair similarity (higher is better)
- **Metric**: Minimum manipulated-pair similarity (higher is better)
- **Evaluation**: Score method-emitted manipulated-pair results and count a manipulated related pair as detected when its similarity exceeds the largest unrelated-pair similarity in the same result artifact.
