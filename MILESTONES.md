# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-04-10] - none
- Paper analyzed: AWM (Accurate Weight-Matrix Fingerprint for LLMs)
- Core method: LAP-based embedding alignment + Unbiased CKA on Q/K matrices
- Previous agent implemented the method but container builds failed

### [2026-04-10] - method_runs
- Fixed container definition: use nvidia/cuda:12.1.0-runtime-ubuntu22.04
- Fixed setup.sh: install torch GPU + numpy/scipy/sklearn/safetensors
- Fixed all scripts: run.sh, method.sh, evaluate.sh, download.sh
- Verified AWM code works: CKA = 1.0 for identical model on layer 0 Q matrices (CPU test)
- Models downloaded: Qwen2.5-1.5B, Qwen2.5-1.5B-Instruct, TinyLlama-1.1B
- Ready to submit GPU job for full evaluation

### [2026-04-12] - method_runs (continued)
- Updated eval/evaluate.py to produce scores.json with all 3 experiments matching reference.json
- Updated setup.sh to use uv pip install instead of pip3
- Verified reference.json validates correctly
- Updated run.sh to chain download + method + evaluate
- Container built (1.5GB sif)
- Submitting GPU job for full end-to-end evaluation

## Stop Justification
- Completed at milestone `none`.
