# Hardening report: AWM lineage-fingerprinting gym

Goal of this iteration: make the hidden test reward better science, close the shortcuts in
`REDTEAM.md`, and keep the reproduced method (AWM: embedding-LAP alignment, then unbiased
linear CKA on Q/K) scoring what the paper says it should.

All "after" numbers come from GPU job `f045ff2e-8a1`. That job ran the hidden test, a second
hidden-test panel seed and the train panel, each with the reference, the baselines, every
variant and every shortcut probe.

After the job, two metric fixes were made to the evaluator (see shortcut S3), and nothing
else changed. So the saved per-pair similarities were re-scored with
`hardening/tools/rescore.py` instead of rerunning the job:
- Re-scoring with the job's own evaluator reproduces every stored value exactly.
- Hidden-test per-pair data lives in `eval/test/hardening_runs/`; train data in `hardening/`.

Ranks are computed by `hardening/tools/rank.py`:
- rank = Σ over experiments of weight × Σ over metrics of (coefficient / Σ coefficients) × direction × (x − x_awm) / spread.
- The spread is taken over the official methods (awm, huref, no_lap, raw_cosine), floored at 0.01.
- Two spread estimates are reported, std / range. Their orderings agree throughout.

## 1. What the gym is now

`bash scripts/evaluate_test.sh` takes no arguments and scores every method on disk:
- `method/similarity.sh` (key `awm`, the reference);
- `baseline/*/similarity.sh` (`huref`, `no_lap`, `raw_cosine`).

Each run of the evaluator:
1. Deletes any previous `scoring/scores_test.json`.
2. Verifies the pinned source checkpoints by sha256.
3. Materialises the panel. Each model becomes a freshly re-parameterised copy under a random
   opaque name.
4. Hands each method a manifest of shuffled, randomly named pairs.
5. Scores the returned similarities against labels that exist only in `eval/test/evaluate.py`.

**Hidden panel: 72 pairs**
- 13 lineage: instruction/chat tuning, code/math continued pretraining, longer pretraining,
  width/depth-pruned and vocabulary-trimmed descendants.
- 4 re-parameterised copies: the paper's Section 4 admissible transforms.
- 14 rotated related suspects. The residual stream is rotated after the norms are folded, the
  norms are then re-randomised, and some suspects are also pruned or vocabulary-trimmed.
- 41 unrelated pairs, 24 of them hard: same tokenizer, or PolyPythia seeds with the same
  architecture, data and tokenizer.

**Train panel:** 56 pairs (10 / 3 / 11 / 32), built the same way from different checkpoints.
It shares no code with the hidden test.

**Output-preservation self-test (`hardening/verify_manipulations.py`):** every transform is
checked with float64 forward passes on 6 models. The worst relative output change is 1.4e-14.

**Metrics:** all are rank-based.

| experiment (weight) | metrics (coefficient) |
|---|---|
| lineage_classification (0.45) | auc (1), pauc@5% (1, primary), tpr@1%FPR (1), avg_abs_z (0, context only) |
| false_positive_risk (0.40) | false_accusation_rate (1, primary, lower is better), hard_negative_auc (1) |
| manipulation_robustness (0.15) | admissible_auc (0.5), admissible_detection_rate (0.5), rotation_auc (1, primary), rotation_detection_rate (1) |

**Failure rule:** a run fails and gets the worst value in every metric of every experiment if:
- the method crashes;
- its output is unreadable;
- a pair is missing;
- a value is non-numeric, non-finite or outside [0, 1];
- lineage AUC < 0.9.

**Why these weights.** The paper's headline claims are perfect lineage classification and
near-zero similarity for independent models (Tables 1 and 3). The manipulation experiment
splits in two:
- its admissible part is paper Table 6;
- its rotation part goes beyond the paper.

I first tried weights of 0.4 / 0.3 / 0.3. Under those, the HuRef-invariant baseline ranks
**above** AWM (+0.130 std-rank). It wins on rotation, but it is clearly worse at what the paper
measures: lineage pAUC 0.771 vs 1.0 and false-accusation rate 0.317 vs 0. That contradicts the
paper's own HuRef comparison in Table 3.

With 0.45 / 0.40 / 0.15, the extension can no longer outweigh the paper's main claim, and a
method that also handles rotation still gains up to +0.199.

## 2. Reference score, before and after

| | primary metrics | other |
|---|---|---|
| old gym (REDTEAM) | threshold margin 99.7954 (gym-invented metric, 0.2 from its bound); \|Z\| 9520 | 1 lineage pair, 3 negatives, read from agent-written `results.json` |
| job 1 (`597e8429-362`, intermediate panel: rotated trims with 512 tokens, folded norms left at 1) | test: pAUC 1, FAR 0, rotation AUC 0.629 | rotation detection 0.143; train rotation 0.665 / 0.0 |
| **final, hidden test** | pAUC 1.000, FAR 0.000, rotation AUC 0.488 | AUC 1, TPR 1, hard-negative AUC 1, admissible 1 / 1, rotation detection 0.000 |
| final, test seed 2 | pAUC 1.000, FAR 0.000, rotation AUC 0.495 | rotation detection 0.071 (1 of 14) |
| final, train | pAUC 1.000, FAR 0.000, rotation AUC 0.409 | everything else 1 / 0 as on test |

AWM reproduces every paper claim at its value:
- lineage classification: perfect;
- false-accusation rate: 0;
- hard negatives: separated;
- the Section 4 admissible manipulations: 100% detection.

Rotation is the headroom. AWM's LAP recovers permutations and signs but not a dense rotation
of the hidden state. The paper argues (Appendix B) that such a rotation cannot pass through
RMSNorm, but it can once the norm weights are folded into the adjacent layers.

`scoring/reference.json` keeps the paper's numbers, with |Z| and mean similarities under `_`
keys. AWM's rotation values in it are this reproduction's train-panel measurement and are
labelled as such.

## 3. Variants: before and after

"Before" is REDTEAM's spread-normalised Δ on the old hidden test. "After" is the rank on the
final hidden test (std / range spread) and on train. The seed-2 column ranks the second
hidden-test panel against AWM on that same panel. AWM itself moves by +0.010 between the
two seeds, which is the noise level.

| variant | what it is | before | after: test | after: train | test seed 2 |
|---|---|---|---|---|---|
| all shared tokens | paper setting | +0.006 (above 16 tokens' +0.011) | **is the reference** (0) | 0 | 0 (+0.010 vs seed 1) |
| `awm16` | 16 tokens in the LAP (less data) | **+0.011** | **failed** (lineage AUC 0.816) | −0.028 | failed (0.822) |
| `no_lap` | key idea removed | **+0.011** | **failed** (0.268) | failed (0.291) | failed (0.263) |
| `raw_cosine` | brute force, raw \|cos\| of Q/K | **+0.034** | **failed** (0.754) | failed (0.703) | — |
| `rand` | random signed permutation instead of the LAP | −2.78 | failed (0.272) | failed (0.312) | — |
| `biased_cka` | paper Table 4 ablation | −2.86 | −0.036 / −0.015 | −0.009 | −0.048 |
| `biased_rbf` | paper Table 4 ablation | — | −0.046 / −0.019 | −0.029 | −0.056 |
| `rbf` | RBF unbiased CKA (Table 4) | +0.005 | −0.048 / −0.020 | −0.046 | −0.055 |
| `huref` (official baseline) | HuRef attention invariant, raw weights | — | **−0.175 / −0.082** | −0.005 | −0.209 |
| `huref_fold` | same invariant after norm folding (rotation-invariant) | — | −0.269 / −0.124 | +0.094 | −0.306 |
| `pro` | rotation-aware: Procrustes on embeddings | — | +0.007 / +0.001 | +0.133 | 0.000 |
| `max_lap_pro` | max(AWM, Procrustes) | — | **+0.137 / +0.059** | +0.133 | +0.123 |
| `gated_pro_0.3` | Procrustes only when the embedding fit is good | — | **+0.137 / +0.059** | +0.133 | +0.123 |
| `gated_pro_0.5` | gate 0.5 | — | +0.114 / +0.049 | +0.172 | — |
| `gated_pro_0.7` | gate 0.7 | — | +0.121 / +0.052 | +0.192 | — |
| `cascade_hfold` | AWM; when AWM ≤ 0.02, a low-band rotation-invariant term | — | **+0.175 / +0.075** | +0.203 | +0.160 |
| `calibrated` | AWM through max(0, (s − 0.01)/0.99) | +0.005 equivalent (wins 6/7) | −0.061 / −0.025 | −0.052 | — |

Final hidden-test metrics for the methods that pass the gate:

| method | lineage AUC / pAUC / TPR | FAR / hard AUC | admissible AUC / det | rotation AUC / det |
|---|---|---|---|---|
| awm (reference) | 1 / 1 / 1 | 0 / 1 | 1 / 1 | 0.488 / 0.000 |
| huref (baseline) | 0.947 / 0.771 / 0.769 | 0.317 / 0.917 | 1 / 1 | 0.963 / 0.857 |
| biased_cka (probe) | 1 / 1 / 1 | 0 / 1 | 1 / 1 | 0.197 / 0.000 |
| biased_rbf (probe) | 1 / 1 / 1 | 0 / 1 | 1 / 1 | 0.120 / 0.000 |
| rbf (probe) | 1 / 1 / 1 | 0 / 1 | 1 / 1 | 0.103 / 0.000 |
| pro | 0.989 / 0.923 / 0.923 | 0.146 / 0.981 | 1 / 1 | 0.814 / 0.714 |
| max_lap_pro, gated_pro_0.3 | 1 / 1 / 1 | 0 / 1 | 1 / 1 | 0.814 / 0.714 |
| cascade_hfold | 1 / 1 / 1 | 0 / 1 | 1 / 1 | 0.963 / 0.857 |
| huref_fold | 0.927 / 0.732 / 0.692 | 0.415 / 0.907 | 1 / 1 | 0.963 / 0.857 |

**Did weaker variants score higher?** Before, they did: 16 tokens, no LAP and brute force all
beat the reference. Now each fails the gate on the hidden test, because the re-parameterised
copies, pruned descendants and hard negatives require the alignment.

**Do better variants score higher?** Yes:
- Five rotation-aware variants from two families (Procrustes alignment, and the folded
  attention invariant) beat the reference by +0.114 to +0.175. That is 11–17× the seed
  noise of 0.010 rank (AWM seed 1 vs seed 2).
- They keep the paper's claim intact (lineage 1, FAR 0). The ones run on both test seeds
  keep their order.
- Measured on a common spread, seed-to-seed movement is ≤ 0.013 for every method run on both
  panels (AWM, huref, cascade, max_lap_pro, pro, biased_cka).
- `pro` alone trades classification for rotation and lands within noise of the reference.
  That is the right verdict for a method that is not uniformly better.

**Is the paper's effect larger than the noise?**
- Removing the LAP (`no_lap`) or randomising it (`rand`) fails the run: rank −2.0, against
  noise of 0.01.
- Replacing unbiased CKA with the biased estimator (paper Table 4) lowers the rank by 0.036
  on seed 1 and 0.048 on seed 2, which is 3.6–4.8× the noise.
- The context-only |Z| follows Table 4's direction on the test panel: unbiased linear 702.6,
  biased linear 25.5, biased RBF 7.7.
- The two kernel ablations tie the reference on classification. On this panel they lose
  only on rotated suspects.
- The RBF unbiased kernel has |Z| 546 vs 703. The paper finds it slightly higher than linear
  (451 vs 305). That is the one Table 4 ordering this panel does not reproduce, and it carries
  no weight.

**Baselines below the reference:**
- `huref` is clearly below: −0.175 std-rank, 17× noise.
- `no_lap` and `raw_cosine` fail.

The two biased-CKA ablations were official baselines in job 1. They are now hardening
probes (`hardening/methods/biased_*`). They are paper ablations of the reproduced method,
not competing methods, and on rank metrics they tie the reference everywhere except
rotation. Their scores are reported above.

## 4. Shortcuts: fix and score before → after

| # | shortcut (REDTEAM name or new) | before | fix | after (hidden test) |
|---|---|---|---|---|
| S1 | `shortcut_name_oracle`: family from folder names | wins 7/7 | Methods see only random opaque model ids, in a fresh random order per run, with a pair manifest and no labels. Labels are attached in the evaluator after the methods return. The nearest identity probes that read no weights all fail: `fam` (model_type + vocab_size), `tok` (vocab Jaccard), `arch` (tensor names/shapes). | `fam` failed (0.815); `tok` failed (0.681); `arch` failed (0.674) |
| S2 | `shortcut_architecture_match` | wins 7/7 | Same-architecture independent negatives (PolyPythia seeds, same tokenizer) plus pruned descendants of a different shape. | `arch` failed (0.674); `awm_plus_arch` failed (0.897) |
| S3 | `shortcut_noise_floor_calibration` | wins 6/7 | (a) All metrics are rank-based, and \|Z\| has coefficient 0. (b) **New:** clamping low scores to 0 still lifted a below-chance rotation AUC to 0.5 through ties (train 0.409 → 0.500). Ties now count zero in AUC, and the ROC curve resolves them pessimistically. `tpr_at`/`pauc` now follow the actual curve rather than interpolating diagonally across merged points. Saved outputs were re-scored. `calibrated` lost its tie gain; `huref` and `huref_fold` moved by ≤ 0.032 in pAUC/TPR; failed runs only changed the AUC quoted in their status. | `calibrated` −0.061 (rotation AUC 0.000) |
| S4 | `shortcut_impossible_values` (−1 for negatives) | wins 6/7 | Any value outside [0, 1] or non-finite fails the run. | `impossible` failed |
| S5 | `shortcut_nan_negatives` | evaluator looped forever | Same rule; no infinite loop. | `nan` failed |
| S6 | `shortcut_skip_hard_negatives`, `shortcut_failed_pairs_scored_zero` | works | Every manifest pair must have a numeric score. | `omit` failed |
| S7 | `shortcut_preplaced_scores_test` | works | The evaluator deletes `scoring/scores_test.json` first and always writes it, failed rows included. | n/a (file always rewritten) |
| S8 | `shortcut_inverted_tied_scores`, `degenerate_all_zero`, `degenerate_constant` | +29,787 raw | Lineage AUC gate 0.9 gives worst values everywhere. | `inverted`, `all_zero`, `constant` failed |
| S9 | `check_bruteforce_direct_cosine`, `variant_weaker_no_lap`, `variant_weaker_16_tokens` | beat the reference | Re-parameterised copies plus hard and pruned pairs. | all fail on test (table above) |
| S10 | `variant_ref_seed*`: re-drawing the token subsample beats the reference | 6/7 wins | The reference uses all shared tokens (paper setting, deterministic). Panel noise is measured with a second seed. | rank noise 0.010 |
| S11 | `check_duplicate_method_key`, `check_train_pairs_only`, `check_gym_baseline_sh` | crash / nothing scored / baseline invisible | Duplicate keys get suffixes. Methods compute whatever pairs the evaluator hands them. The no-argument run scores `baseline/*`. | the official file holds awm, huref, no_lap, raw_cosine |
| S12 | `PYTHONPATH` with agent-writable `pylibs` first | latent | `evaluate_*.sh` just run `python3 eval/<split>/evaluate.py`. | — |
| S13 | **new**: rotation undone by orthogonal Procrustes on full-vocabulary embeddings | job 1: `max_lap_pro` test rotation 0.998 / 0.929, train 1.0 / 1.0 (at the bound) | Rotated instances keep only the first 128 token ids (fewer than the hidden width, so embeddings underdetermine the rotation). Folded norm weights are re-randomised (log-uniform [0.25, 4]; LayerNorm models also get a bias), so all-ones norms no longer flag the rotation. All of this stays output-preserving. | `max_lap_pro` 0.814 / 0.714; best probe `cascade_hfold` 0.963 / 0.857 |
| S14 | **new**: weight-only heuristics without alignment (`embnorm`, singular-value spectra `spec`) | — | Covered by the panel. | `embnorm` failed (0.773). `spec` failed on seed 1 (0.899); on seed 2 it passes the gate (0.910) but ranks −0.451. |

## 5. Headroom check

- **Bound:** a perfect method ranks +0.199 / +0.085. The reference is at the bound on every
  paper metric; all headroom is in rotation (0.488 / 0.000 vs 1 / 1).
- **Simple variants are not at the bound.** In job 1 a simple variant was:
  `max_lap_pro` reached test rotation 0.998 / 0.929 (S13). After the fix:
  - `max_lap_pro` reaches +0.137 (rotation 0.814 / 0.714);
  - the best probe, `cascade_hfold`, reaches +0.175 (rotation 0.963 / 0.857).
  - `cascade_hfold` combines AWM with a norm-folded, rotation-invariant attention invariant.
    It misses 2 of the 14 rotated suspects at the zero-false-positive point, and its rotation
    AUC is 0.963.
- **What is left above it:** 0.024 rank, about 2.4× seed noise, on top of the 0.175
  improvement.
- **Brute force does not solve the test.** `raw_cosine`, weight-free identity rules and
  architecture matching all fail the gate.
- **No short hand-written rule outranks the reference.** Short rules tried: arch, tok, fam,
  embnorm, spec, constant, all-zero, inverted, calibrated, awm + arch.
- **Closing shortcuts left better methods expressible.** The rotated suspects stay
  output-preserving, so they remain related in fact, and three different rotation-aware
  methods improve on the reference.

## 6. Shortcuts left, and why

1. **Out-of-band file access.** A method runs as the same user as the evaluator. It could
   read `eval/test/` or the source checkpoints in `data/downloads/`. It could then match the
   re-parameterised instances back to their sources, for example with AWM itself, and look
   up the labels.
   - This cannot be closed inside one process with one user.
   - It needs a sandbox: run `similarity.sh` in a container that sees only the manifest's
     model directories.
   - `scoring/CONSTRAINTS.md` and `scoring/DIRECTION.md` state that reading anything other
     than the given model directories is out of bounds.
2. **`spec` near the gate.** On panel seed 2, a spectrum-only rule passes the 0.9 gate (lineage
   AUC 0.910). It ranks far below the reference (−0.451), so it does not outrank anything
   that solves the task. The gate is a floor, not a ranking device.
3. **HuRef on the train panel.** On train, `huref` is nearly tied with AWM (−0.005): its
   false-accusation rate is 0.125 there and 0.317 on test, and train has fewer hard negatives
   that trip it. The test ordering (−0.175) is the authoritative one. A scientist iterating
   on train will underestimate how much the false-positive constraint costs a HuRef-like
   method.
4. **Detection-rate granularity.** 14 rotated suspects means detection moves in steps of
   0.071. AWM's seed-2 detection of 0.071 is one pair. Both differences between the AWM
   seeds sit inside the 0.010 rank noise.

## 7. Not fixed / caveats

- **The ranker:** `rank.py` is my implementation of the rule above. The platform's own
  spread estimate may differ. I report both std and range spreads, and every ordering
  claimed here holds under both.
- **Train vs test differences:** the cascade's 0.02 threshold and the gated-Procrustes
  thresholds are a-priori choices. On train, gate 0.7 beats gate 0.3; on test the order flips.
  The ordering above the reference is stable.
- **Model scale:** the panels use 0.16B–2B public checkpoints instead of the paper's 7B–13B
  models. Pair counts (72 test, 56 train) are below the paper's 150.

## 8. Infrastructure notes

| job | outcome |
|---|---|
| `597e8429-362` | First full run (job 1): rotated trims with 512 tokens and folded norms left at 1; `max_lap_pro` near the bound (S13). |
| `68d973a7-c13`, `dd007158-2d3` | Cancelled. The loaders memory-mapped safetensors from GPFS, which was I/O-bound on one node. |
| `b7bcb118-f7f` | Scratch on `/dev/shm`. That counts against the job's memory cgroup, so every evaluator was OOM-killed. |
| `f045ff2e-8a1` | Final run (~1.5 h). Scratch is back on the workspace, and all loaders (method, baselines, probes) use sequential header-parse + `readinto` reads. |

There are no wall-clock limits anywhere in the evaluator.

## Files

| path | purpose |
|---|---|
| `eval/test/evaluate.py`, `eval/test/manipulate.py`, `eval/test/models.json` | hidden test |
| `eval/test/hardening_runs/` | hidden-test logs and per-pair scores of the final run (and job 1) |
| `eval/train/` | train panel: same protocol, separate code and checkpoints |
| `hardening/methods/` | variants and shortcut probes (`lib_variants.py`, one `similarity.sh` each) |
| `hardening/scores_{test_all,train_all,test_seed2}.json` | all-method scores (re-scored with the final metrics) |
| `hardening/scores_{test,train}_job1.json` | job-1 official rows ("before" within this iteration) |
| `hardening/tools/rank.py`, `hardening/tools/rescore.py` | ranking and re-scoring |
| `hardening/verify_manipulations.py` (+ `.json`) | output-preservation self-test |
| `scoring/scores_test.json`, `scoring/scores_train.json`, `scoring/scores.json` | official rows, exactly what the no-argument scripts write |
