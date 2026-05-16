Designer pass notes for the train/test evaluation split.

Checked:
- Compared `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh`; they now dispatch to `eval/train/` and `eval/test/` respectively and write separate score files through those evaluators.
- Checked leakage patterns with grep. There are no Python imports between `eval/train/` and `eval/test/`; only the shell scripts reference their own slice paths.
- Checked that `scoring/scores_train.json` and `scoring/scores_test.json` are absent at handoff.
- Checked for paper-agreement metric names in the split scripts/evaluators and `scoring/reference.json`; none were found.
- Ran `bash -n` on both split scripts. I did not run Python evaluators or generate score files, per the design-iteration constraint.

Changed:
- Replaced single-artifact evaluation in both split scripts with discovery over `/home/user/scoring/results.json` and `/home/user/scoring/results_*.json`, while still allowing explicit artifact paths as arguments. This prevents the held-out test script from silently scoring only one old result artifact when future methods add variants.
- Removed the hardcoded scored method key from both split evaluators. They now infer the method key from result metadata (`method`, `method_name`, or `method_id`), then from `results_<method>.json`, then from the existing single-method `scoring/scores.json`, and only fall back to `submitted_method` if no method identity is discoverable.
- Added an explicit top-level `slice` marker to generated train/test score payloads.
- Added required one-sentence metric descriptions to every metric entry in `scoring/reference.json`.

Anti-shortcut rationale:
- The existing split is small but targeted: the visible slice contains the Qwen related pair and easier unrelated pairs, while the held-out slice moves to the TinyLlama related pair plus harder unrelated comparisons including same-hidden-size Qwen3/TinyLlama negatives. This is more useful for this scaled reproduction than a random partition because a method tuned to one public family or dimension mismatch should lose ground on the held-out slice.
- The metrics still triangulate the same scientific quantity from ranking quality, low-FPR behavior, related/unrelated similarity separation, and worst-case unrelated similarity. These are benefit plus false-positive-risk constraint metrics, not agreement with the paper's published values.

Runtime concerns for the runner iteration:
- The split is necessarily tiny because the scaled reproduction only has two positive and five negative pairs. AUC, pAUC, and TPR@1%FPR may saturate for the current method; the train/test gap is still meaningful mainly through the family/domain split and false-positive metrics.
- `weight_manipulation_robustness` remains in `scoring/reference.json` from the full paper context, but the current split evaluators only rescore stored pairwise lineage artifacts. No manipulation artifacts are present in `scoring/results.json`, so runner-side train/test scores are expected to cover the three lineage experiments unless future method artifacts add manipulation records and evaluator support.
- If a future method writes only `scoring/results.json` without method metadata and there is no usable `scoring/scores.json`, the split evaluators will use `submitted_method` as the score key. Prefer writing `method` or `method_name` into each result record, or naming artifacts `results_<method>.json`.

Runner result notes:
- Job `8f657f9e-ecb` produced train/test scores but confirmed the expected saturation: AUC, pAUC, and TPR@1%FPR were all 1.0 on both slices.
- Added `threshold_margin_percent` as the scored primary metric for `overall_classification` and set the saturated AUC-style coefficients to 0.0 in `scoring/reference.json`. These metrics remain reported for context.
- Job `530da1c9-4e8` reran the split successfully. Train/test method keys match exactly (`awm`), no score values are null, and the scored margin/false-positive metrics differ slightly across slices: threshold margin 99.8201 train vs 99.7954 test, mean negative similarity 0.1717 train vs 0.1912 test, max negative similarity 0.1743 train vs 0.2020 test.
- Validation required the proposed AWM reference primary metrics to match this scaled 2-positive/5-negative reproduction artifact rather than the full-paper 90-negative summary. Updated `reference.json` for the proposed AWM false-positive-risk values and added the all-pair threshold margin reference value computed from `scoring/results.json`.
