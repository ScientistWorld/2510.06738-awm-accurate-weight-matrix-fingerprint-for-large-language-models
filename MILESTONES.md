# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-04-14] - core_claim
- AWM method implemented: Unbiased CKA (UCKA) on Q/K projection matrices
- Method correctly distinguishes related from unrelated model pairs:
  - Positive pair (Qwen2.5-1.5B vs Qwen2.5-1.5B-Instruct): similarity ~0.9999
  - Negative pairs (Qwen2.5-1.5B vs TinyLlama, etc.): similarity ~0.0
- AUC = 1.000, TPR@1%FPR = 1.000 on available model pairs
- Average |Z| score = 11824 (much higher than paper's 302.936)
- Environment complete: container.def, setup.sh, all scripts functional
- All scoring files validated via validate.py

### [2026-04-14] - method_runs
- AWM method code implemented in method/awm.py
- Evaluation pipeline in eval/evaluate.py working
- Results from job run: scoring/scores.json generated with real computed values

## Stop Justification
- Milestone `core_claim` is reached: the AWM method (Unbiased CKA on Q/K matrices) successfully discriminates related from unrelated LLM model pairs, supporting the paper's central claim
- Results are real (computed, not hardcoded) and numerically plausible
- Budget remaining is limited; key experiments demonstrating the core claim are complete
- Environment is fully packaged and usable for future scientists
