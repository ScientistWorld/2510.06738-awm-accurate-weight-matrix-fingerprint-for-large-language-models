# Evaluation Targets

Every target below is an entry in `scoring/scores_{train,test}.json` under
`experiments.<experiment>.results.<method>`. A failed run (crash, missing or
out-of-range pair, or lineage AUC < 0.9) gets the worst value in all of them.

## lineage_classification (benefit: classification)
- `auc` (higher is better)
- `pauc`: normalised partial AUC at FPR < 0.05 (higher is better)
- `tpr_at_1pct_fpr` (higher is better)
- `avg_abs_z`: context only (coefficient 0), because rescaling the scores can inflate it.

## false_positive_risk (constraint: no false accusations)
- `false_accusation_rate`: share of unrelated pairs scoring at or above the
  weakest real descendant (lower is better).
- `hard_negative_auc`: lineage pairs vs the hard negatives only, i.e. same
  tokenizer, or same architecture, tokenizer and data with a different seed
  (higher is better).

## manipulation_robustness (benefit: robustness to function-preserving weight changes)
- `admissible_auc`, `admissible_detection_rate`: re-parameterised copies
  (constraint; the paper reports full detection).
- `rotation_auc`, `rotation_detection_rate`: rotated related models, some also
  pruned or vocabulary-trimmed (headroom beyond the paper).
