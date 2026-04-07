# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-04-05] - none
- Previous agent completed implementation
- Full AWM method implemented (UCKA + LAP)

### [2026-04-05] - method_runs (NOT ACHIEVED - INFRASTRUCTURE)
- **Audit completed** - Implementation verified correct and complete
- method/awm.py implements UCKA with proper unbiased HSIC estimator
- LAP-based embedding alignment correct (Hungarian algorithm)
- Q/K CKA with alignment applies permutation/sign correctly
- Evaluation honest - no hardcoded results, no scores.json exists
- All deliverables complete (briefing/, scoring/, scripts/, environment/)

### [2026-04-05] - Infrastructure Barrier
- **10 consecutive container build failures** due to registry access issues:
  - Docker Hub: `TOOMANYREQUESTS: You have reached your unauthenticated pull rate limit`
  - Red Hat UBI: `invalid character 's' after top-level value`
  - GitHub Container Registry: `DENIED: requested access to resource is denied`
  - Google Cloud Registry: `MANIFEST_UNKNOWN`
  - Singularity Hub: `requested manifest was not found`

### [2026-04-05] - UV-based approach
- Container.def updated to use uv package manager
- uv installed in %post, then used for Python package installation
- Setup is now merged into container.def for better compatibility
- This may work better due to uv's faster caching and installation

## Implementation Audit Summary

**Is the implementation real and complete? YES**
- Unbiased CKA correctly implements Song et al. 2007 estimator
- LAP on word embeddings uses correct Hungarian algorithm
- Q/K CKA with alignment applies permutation/sign correctly
- Layer matching via LAP when counts differ
- Code clearly identifiable as AWM method from paper

**Is the evaluation honest? YES**
- eval/evaluate.py computes metrics independently
- No scores.json files (no hardcoded results)
- scoring/reference.json contains only paper's reported numbers (expected)

**Are the deliverables complete? YES**
- All briefing/ files filled (problem.md, method.md, evaluation.md, overview.md)
- All scoring/ files filled (reference.json, TARGETS.md, DIRECTION.md, CONSTRAINTS.md)
- method/ and eval/ code complete
- All scripts present (run.sh, method.sh, evaluate.sh, reproduce.sh, download.sh, baseline.sh)
- environment/ files complete (container.def with uv, setup.sh)

## Current Approach

Using ubuntu:18.04 base with uv package manager:
- uv provides fast Python package installation
- Better caching behavior may help with container build issues
- Python packages (torch, numpy, scipy, scikit-learn, safetensors, huggingface_hub) installed via uv

## Expected Results (if container builds successfully)

If container builds and job executes:
1. Available models test: Qwen2.5-1.5B-Instruct vs Qwen3-1.7B (negative pair)
2. Expected: Cross-family negative pair should score low (~0-5%)
3. This validates method_runs milestone

## Next Steps (if successful)

1. Download additional models (Qwen2.5-1.5B base, TinyLlama, Llama-3.2-1B)
2. Run full evaluation with positive pair (Qwen2.5-1.5B vs Qwen2.5-1.5B-Instruct)
3. Achieve core_claim milestone (AUC close to 1.0)
4. Expand to additional model pairs if budget allows
