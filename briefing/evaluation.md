# Evaluation: LLM Model Lineage Verification

## Protocol

`scripts/evaluate_train.sh` (public panel) and `scripts/evaluate_test.sh`
(hidden panel) use the same protocol:

1. The pinned source checkpoints (sha256-checked, fetched by
   `scripts/download.sh`) are turned into a panel of model directories. Every
   model a method sees is a fresh, output-preserving re-parameterisation of
   its source: hidden units permuted, signs flipped, matrices rescaled, and
   attention heads permuted and rotated compatibly with the position encoding.
   It is saved under an opaque random name with a sanitised config. Some
   suspects additionally get one or more of:
   - **rotation**: the normalisation weights are folded into the adjacent
     layers, the whole hidden state is rotated by a random orthogonal matrix,
     and the norms get random weights again (output preserving);
   - **width pruning**: 25% of the hidden dimensions removed (lossy);
   - **depth pruning**: about 25% of the blocks removed (lossy);
   - **vocabulary trimming**: only the first 512 or 128 token ids kept; the
     model is unchanged on the kept tokens.
2. Every method on disk (`method/` and each `baseline/<name>/` holding a
   `similarity.sh`, or the directories given as arguments) is run once on the
   same manifest, with the pairs in random order.
3. Only after all methods have returned are the labels attached and the
   metrics computed.

Pair types:

| group | meaning |
|---|---|
| lineage | suspect derived from the base by real post-training (fine-tuning, continued pretraining, chat/RL tuning), possibly also pruned or vocabulary-trimmed |
| copy | suspect is the base itself, only re-parameterised |
| rotation | suspect is related (copy or real descendant) and its hidden state is rotated; some are also width-pruned or vocabulary-trimmed |
| negative | unrelated pair: different families; same tokenizer but independently trained; same architecture, tokenizer and data but a different training seed; suspects pruned, rotated or trimmed |

The train panel uses small models (0.16B–0.6B; Qwen2.5, Qwen3, SmolLM2,
Pythia with seed variants). The hidden test uses larger models from
partly different families (around 0.4B–2B) with the same kinds of pairs.
No checkpoint appears in both panels.

## Metrics

All metrics depend only on the ranking of the scores, except `avg_abs_z`,
which is reported for context with coefficient 0.

**lineage_classification** (lineage pairs vs all negatives)
- `auc`: ROC AUC. A related pair must score strictly above an unrelated pair
  to count; ties count zero. All ROC-based metrics treat ties pessimistically.
- `pauc`: ROC area for FPR < 0.05, normalised by 0.05.
- `tpr_at_1pct_fpr`: TPR at 1% FPR, read off the ROC curve (consecutive ROC
  points joined by straight segments; ties pessimistic).
- `avg_abs_z`: mean |z| of lineage scores against the negative distribution (context only).

**false_positive_risk**
- `false_accusation_rate` (lower is better): fraction of negatives scoring at
  or above the weakest lineage pair. It measures the innocent models accused
  at the threshold that catches every real descendant.
- `hard_negative_auc`: AUC of lineage pairs vs the hard negatives only (same
  tokenizer, or same architecture, data and tokenizer).

**manipulation_robustness**
- `admissible_auc`, `admissible_detection_rate`: re-parameterised copies vs
  negatives. Detection means scoring above every negative.
- `rotation_auc`, `rotation_detection_rate`: rotated related suspects vs
  negatives, with detection defined the same way.

## Failure Handling

The run scores as **failed**, with the worst value in every metric of every
experiment, if the method:
- exits non-zero;
- writes unreadable output;
- misses a pair or writes a non-numeric, non-finite or out-of-range value;
- reaches a lineage AUC below 0.9.

A method that fails the basic task therefore never outranks one that solves it.

## Ranking

The rank is the coefficient-weighted improvement over the reference in each
metric's `higher_is_better` direction, normalised by spread, and weighted per
experiment as given in `scoring/reference.json`.

Experiment weights: lineage_classification 0.45, false_positive_risk 0.40,
manipulation_robustness 0.15. Within manipulation_robustness the rotation
metrics have coefficient 1 and the admissible metrics 0.5. `avg_abs_z` has
coefficient 0. Because every metric is rank-based, a monotone recalibration
of the scores changes nothing.
