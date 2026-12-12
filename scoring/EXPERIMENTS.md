# Experiments

All three experiments are computed from one run of a method on one panel of
model pairs (`scripts/evaluate_train.sh` for the public train panel,
`scripts/evaluate_test.sh` for the hidden test panel). Every model shown to a
method is an output-preserving re-parameterisation of its source checkpoint,
under an opaque name. All scored metrics depend only on how the method ranks
pairs, so rescaling or recalibrating scores cannot change them.

## lineage_classification
Can the method tell real descendants from unrelated models? Positives are real
post-training lineages: chat/instruction tuning, long continued pretraining
on code or math, longer pretraining of the same run, plus pruned and
vocabulary-trimmed descendants. Negatives are all unrelated pairs. This is the
paper's main claim (perfect classification across post-training types).

## false_positive_risk
Does the method avoid accusing innocent models? It measures how many unrelated
pairs would be flagged at the threshold that catches every real descendant,
and how well descendants are separated from the hardest unrelated pairs:
independently trained models with the same tokenizer, and models with the same
architecture, tokenizer and training data that differ only in the random
seed. This is the paper's near-zero false-positive claim, and it is the
constraint any improvement must keep.

## manipulation_robustness
Does detection survive weight changes that leave the model's function intact?
Two parts:
1. Re-parameterised copies of a base model (the manipulations the paper
   analyses and reports as fully detected).
2. Related models whose whole hidden state has been rotated after folding the
   normalisation layers (function preserved exactly). Some of these are also
   width-pruned or have a vocabulary trimmed far below the hidden size. This
   part goes beyond the paper and is where current methods fall short.
