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
- Models downloaded: Qwen2.5-1.5B, Qwen2.5-1.5B-Instruct, TinyLlama-1.1B, Qwen3-1.7B
- Container built (1.5GB sif) — ready for GPU evaluation

### [2026-04-12] - method_runs (continued)
- All 4 models fully available (Qwen2.5-1.5B 2.9GB, Qwen2.5-1.5B-Instruct 2.9GB, TinyLlama-1.1B 2.1GB, Qwen3-1.7B 3.8GB)
- Previous job submission aborted by scheduler before first attempt
- Resubmitting GPU job: evaluates 1 positive (Qwen2.5-1.5B vs Qwen2.5-1.5B-Instruct) + 2 negative pairs
- Expected: AUC=1.0, positive sim ~99%, negative sim ~0-1%