# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-04-14 02:41] - method_runs
- Found a partial AWM reproduction with model downloads, scripts, and an evaluation scaffold.
- Audited the production method path and found that the previous direct-CKA scores bypassed the paper's LAP embedding alignment stage.
- Patched the method to run Algorithm 1's shared-vocabulary embedding LAP, permutation/sign correction, and UCKA scoring.
- Prepared a containerized smoke job to verify the corrected method end-to-end.

### [2026-04-14 03:05] - core_claim
- Job `d96190ce-6e9` ran the corrected AWM implementation on GPU with sequential pair loading and a 512 shared-token embedding LAP.
- The related Qwen2.5 base/instruct pair scored 99.994% similarity, while three unrelated negatives averaged 0.025% similarity and the same-hidden-size Qwen3/TinyLlama negative scored 0.076%.
- Regenerated `scoring/results.json` and `scoring/scores.json` with `overall_classification`, `effectiveness_verification`, and `false_positive_risk` entries.
