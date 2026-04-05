# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-04-04] - method_runs
- Implemented AWM (Accurate Weight-Matrix Fingerprint) method from scratch
  - Unbiased CKA (UCKA) with linear kernel
  - LAP-based embedding alignment (Hungarian algorithm)
  - Layer matching for different layer counts
  - Q/K matrix similarity computation
- Set up environment (container.def with CUDA base, setup.sh with Python packages)
- Filled in all briefing files (problem.md, method.md, evaluation.md, overview.md)
- Filled in scoring/ files (reference.json, TARGETS.md, DIRECTION.md, CONSTRAINTS.md)
- Wrote evaluation code (eval/evaluate.py)
- Wrote all scripts (download.sh, method.sh, evaluate.sh, reproduce.sh, baseline.sh, run.sh)
- Submitted first GPU job to download models and run evaluation

### [2026-04-04] - none (initial)
- Read the paper thoroughly
- Identified key components: LAP, UCKA, embedding alignment
- Cloned paper's GitHub repository for reference
- Analyzed paper's experimental setup and reported numbers
