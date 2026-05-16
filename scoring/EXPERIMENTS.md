# Experiments

## overall_classification
Tests whether a lineage-verification method can correctly classify model pairs as related or unrelated based on pairwise similarity scores. Reports standard ROC-based metrics and distribution-separation metrics; on this scaled split, the worst-case threshold margin is also scored so the benchmark remains sensitive after perfect rank ordering.

## effectiveness_verification
Tests that related model pairs produce high similarity scores while unrelated model pairs produce near-zero similarity scores, establishing the fundamental effectiveness of the fingerprinting approach.

## false_positive_risk
Tests the risk of falsely accusing independent (unrelated) models of being derived from a base model. Lower similarity scores for independent pairs indicate lower false-positive risk, which is critical for practical deployment of any lineage-verification method.

## weight_manipulation_robustness
Tests whether a related model pair remains detectable after weight-space manipulations that are meant to obscure lineage while preserving the model's behavior. The scored result is based on method-produced manipulated-pair artifacts, not on evaluator-side regeneration.
