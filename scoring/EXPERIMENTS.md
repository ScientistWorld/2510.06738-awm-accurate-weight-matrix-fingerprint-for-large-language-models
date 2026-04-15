# Experiments

## overall_classification
Tests whether a lineage-verification method can correctly classify model pairs as related or unrelated based on pairwise similarity scores. Uses standard ROC-based classification metrics to measure how well the method separates positive (related) pairs from negative (unrelated) pairs.

## effectiveness_verification
Tests that related model pairs produce high similarity scores while unrelated model pairs produce near-zero similarity scores, establishing the fundamental effectiveness of the fingerprinting approach.

## false_positive_risk
Tests the risk of falsely accusing independent (unrelated) models of being derived from a base model. Lower similarity scores for independent pairs indicate lower false-positive risk, which is critical for practical deployment of any lineage-verification method.

## weight_manipulation_robustness
Tests whether lineage evidence remains detectable after controlled parameter-space manipulations intended to obscure ancestry. Each manipulated checkpoint should still be classified as related to the original base checkpoint.
