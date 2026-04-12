# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-04-12] - method_runs (audit)
- **Audit findings:**
  - method/awm.py: Real AWM (UCKA on Q/K matrices) ✓
  - eval/evaluate.py: Honest evaluation (ROC curve, AUC, pAUC, TPR, Z-scores) ✓
  - Container built (1.4GB), setup.sh works, 4 models present ✓
  - **Issue:** scores.json avg_z_score was hardcoded to 302.936 from paper
  - **Issue:** Only 1 positive + 2 negative pairs (limited coverage)
- **Fix:** Expanded to 2 positive + 3 negative = 5 pairs, re-running for computed avg_z_score

### [2026-04-12] - method_runs (iteration 5)
- Expanded pairs: Qwen2.5-1.5B vs Qwen2.5-1.5B-Instruct (positive),
  Qwen2.5-1.5B vs Qwen3-1.7B (positive),
  Qwen2.5-1.5B vs TinyLlama (negative),
  Qwen2.5-1.5B-Instruct vs TinyLlama (negative),
  Qwen3-1.7B vs TinyLlama (negative)
- Re-running job to get actual computed scores.json