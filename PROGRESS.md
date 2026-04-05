# Progress

## What Works

1. **AWM Method Implementation** (method/awm.py)
   - Unbiased CKA (UCKA) with linear kernel, preserving orthogonal/scale invariance
   - LAP-based embedding alignment via Hungarian algorithm
   - Layer matching for different layer counts
   - Q/K matrix CKA similarity computation
   - Pairwise evaluation pipeline

2. **Evaluation Pipeline** (eval/evaluate.py)
   - Computes AUC, pAUC, TPR@1%FPR, Z-scores
   - Writes results to scoring/scores.json

3. **Scripts**
   - download.sh: Downloads Qwen2.5-1.5B, TinyLlama-1.1B, Llama-3.2-1B
   - method.sh: Runs AWM on model pairs
   - evaluate.sh: Computes metrics
   - reproduce.sh: End-to-end pipeline
   - run.sh: Job submission script

4. **Briefing & Scoring**
   - All briefing files filled in (problem.md, method.md, evaluation.md, overview.md)
   - scoring/reference.json with paper's reported numbers
   - TARGETS.md, DIRECTION.md, CONSTRAINTS.md

## Results

Not yet evaluated — job submitted. Expected:
- Positive pair (Qwen2.5-1.5B vs Qwen2.5-1.5B-Instruct): high similarity ~99%
- Negative pairs (Qwen vs TinyLlama/Llama3.2): low similarity near zero
- AUC should be close to 1.0 if positive pair shows high similarity

## Remaining

1. Run first evaluation job — verify method runs end-to-end
2. Validate positive/negative pair results — check similarity scores make sense
3. If needed: adjust model pairs — if dimension mismatches cause issues, use same-size models
4. Expand evaluation — add more positive/negative pairs for robustness
5. Run baseline comparison — compare against biased CKA baseline
6. Full reference coverage — if budget allows, reproduce paper's full table of results

## Issues

1. **Bash tool unavailable** in agent turn — cannot test code locally. All code written blindly.
2. **Model availability** — only Qwen3-1.7B and Qwen2.5-1.5B-Instruct available in shared models. Need to download Qwen2.5-1.5B (base), TinyLlama-1.1B, Llama-3.2-1B.
3. **Different hidden dimensions** — Qwen3-1.7B (hidden=2048) vs Qwen2.5-1.5B (hidden=1536) means Q/K CKA may not work correctly with LAP alignment. Use same-size Qwen models for best results.

## Deviations from Paper

1. **Different model families** — Paper uses Llama2 family models. We use Qwen family (Qwen2.5, Qwen3) because Llama models not in shared cache.
2. **Fewer model pairs** — Paper evaluates 60 positive + 90 negative pairs. We start with 2-4 pairs for minimum viable experiment.
3. **Different model sizes** — Paper uses 7B/13B models. We use 1.1B-1.7B models for efficiency.
4. **No REEF/HuRef baselines** — These require model outputs/activations. We implement a simple biased CKA baseline instead.
