# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-04-14 02:41] - method_runs
- Found a partial AWM reproduction with model downloads, scripts, and an evaluation scaffold.
- Audited the production method path and found that the previous direct-CKA scores bypassed the paper's LAP embedding alignment stage.
- Patched the method to run Algorithm 1's shared-vocabulary embedding LAP, permutation/sign correction, and UCKA scoring.
- Prepared a containerized smoke job to verify the corrected method end-to-end.
