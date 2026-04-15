# Reproduction Checklist

Check off items as you complete them. Order doesn't matter — work however makes sense for this paper.

## Briefing
- [x] `briefing/problem.md` (method-agnostic)
- [x] `briefing/evaluation.md` (method-agnostic)
- [x] `briefing/method.md`
- [x] `briefing/overview.md`

## Scoring
- [x] `scoring/reference.json` — paper's reported numbers
- [x] Workspace validated via `python validate.py`
- [x] `scoring/scores.json` — reproduced numbers from the corrected LAP-enhanced method
- [ ] `scoring/scores.json` — weight-manipulation robustness numbers from fresh job
- [x] `scoring/TARGETS.md` — primary, constraint, and ablation targets
- [x] `scoring/CONSTRAINTS.md` — what a scientist must hold fixed
- [x] `scoring/DIRECTION.md` — research direction scope for scientist
- [x] `scoring/EXPERIMENTS.md` — experiment descriptions

## Code
- [x] Evaluation code in `eval/`
- [x] Method implementation in `method/`

## Scripts
- [x] `scripts/evaluate.sh`
- [x] `scripts/reproduce.sh`
- [x] `scripts/download.sh` (idempotent, size comment at top)
- [x] `scripts/method.sh`
- [x] `scripts/run_manipulation.py`

## Environment
- [x] `environment/container.def` + `environment/setup.sh`

## Data
- [x] Dataset acquired (Qwen2.5-1.5B, Qwen3-1.7B, TinyLlama-1.1B)
- [x] Pretrained models downloaded

## Milestones
- [x] `method_runs` — AWM method executes end-to-end without errors
- [x] `core_claim` — AWM method discriminates related from unrelated model pairs after the layer-assignment patch
- [x] `core_claim_plus` — AWM discriminates related/unrelated pairs on a second positive family and unequal-depth negatives
- [ ] `secondary_claims` — AWM also passes explicit weight-manipulation robustness evaluation
