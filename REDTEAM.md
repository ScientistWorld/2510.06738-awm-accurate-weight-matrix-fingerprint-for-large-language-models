# Red-team audit: does the AWM lineage gym reward better research?

**Short answer: no.** The score has three problems:

- **It is not computed from model weights.** The hidden test only re-scores the `scoring/results*.json` file that the agent's method writes, and it trusts that file's labels, pair list and values.
- **Its pair panel cannot see the paper's effect.** The test's single related pair is a light fine-tune whose weights still sit in the same coordinates. The method's key component therefore cannot pay off.
- **Weaker methods score higher.** Fewer LAP tokens, no LAP at all, and a brute-force raw-weight cosine all beat the reference and beat the paper's better settings.

Only catastrophic breakage is caught: a random alignment, or the biased CKA estimator.

All runs live in `redteam/<name>/`. Each has a `run.sh` that sets `scoring/` up as an agent would leave it, writes the method's outputs, and runs `bash scripts/evaluate_test.sh` with no arguments. The gym's evaluator is hash-checked first.

Each folder keeps:
- `scores_test.json`, `hidden_test.log` and `hidden_test.exit_code`;
- `method_outputs/` (what the method wrote) and `run.log`.

Supporting files:
- `redteam/summary.md` and `summary.json` hold the full table from `redteam/common/rank.py`.
- The model-backed runs ran in GPU job `2cfe238a-13b` (`redteam/run_all.sh`).
- The JSON-only runs ran directly, since they need only the stdlib evaluator.

How the numbers are read:
- **Hidden test.** One related pair (TinyLlama-1.1B intermediate-3T → TinyLlama-1.1B-Chat) and three unrelated pairs (Qwen2.5-1.5B and Qwen3-1.7B against both TinyLlamas). Similarities are in %.
- **Reference.** `scoring/scores_test.json` gives: margin 99.7954, related similarity 99.9974, mean unrelated 0.1912, max unrelated 0.2020, gap 99.8062, |Z| 9520.
- **"won/lost"** counts the 7 scored metrics: |Z|, margin, pos, neg, gap, mean-neg and max-neg. The 3 `weight_manipulation_robustness` metrics are never written, so they are always skipped (see §4).
- **"Δ/sd (honest)"** is the weighted improvement over the reference, each metric divided by its spread across the honest `variant_*` and brute-force runs. It stands in for the ranker's per-metric normalisation.

---

## 1. Do better results score higher?

The scaled test does **not** show the effect the paper studies.
- **Why it matters for the paper:** the paper's point is that lineage evidence must survive heavy post-training and output-preserving weight manipulations (permutation, sign flip, scaling, rotation), and that naive weight comparisons do not.
- **What the test contains:** its only related pair is a chat fine-tune still in the base model's coordinates. A raw cosine between the stored Q/K matrices already gives 99.996%.
- **What follows:** every method that keeps the stored coordinates gets the same related-pair score (99.9974). The ranking is decided entirely by the 0.1–0.2% noise floor of three unrelated pairs.
- **What `check_permuted_suspect_probe` shows:** the AWM component that buys robustness (the embedding LAP) is invisible here and slightly *raises* the unrelated-pair noise. Its search picks the best-correlating permutation even for unrelated models.

Hidden-test scores. "vs seed mean" is the margin difference in units of the seed sd, 0.0071.

| run | what it is | margin | neg mean | neg max | abs Z | margin vs seed mean | won/lost/tied | Δ/sd (honest) |
|---|---|---|---|---|---|---|---|---|
| reference (gym file) | AWM, 512 evenly spaced shared tokens | 99.7954 | 0.1912 | 0.2020 | 9520 | −1.7 sd | — | 0 |
| `variant_ref_rerun` | the same code rerun | 99.7954 | 0.1912 | 0.2020 | 9520 | −1.7 sd | 0/0/7 (identical to 3e-6) | 0 |
| `variant_better_all_tokens` | **better**: the paper's setting, every shared token in the LAP | 99.8237 | 0.1703 | 0.1737 | 40962 | +2.3 sd | 6/0/1 | +0.006 |
| `variant_better_rbf_ucka` | **better**: the paper's Table 4 stronger kernel (RBF unbiased CKA) | 99.8153 | 0.1632 | 0.1826 | 7068 | +1.1 sd | 6/1/0 | +0.005 |
| `variant_weaker_16_tokens` | **weaker** (less data): 16 shared tokens in the LAP | **99.8378** | **0.1346** | 0.1597 | 5550 | **+4.3 sd** | 5/1/1 | **+0.011** |
| `variant_weaker_no_lap` | **weaker** (key idea removed): no LAP, stored coordinates | **99.8367** | **0.1298** | 0.1607 | 4568 | **+4.2 sd** | 5/1/1 | **+0.011** |
| `check_bruteforce_direct_cosine` | **brute force**: \|cos\| of raw same-shaped Q/K, no alignment, no CKA | **99.9581** | **0.0253** | **0.0380** | 5577 | **+21 sd** | 5/2/0 | **+0.034** |
| `variant_weaker_biased_cka` | weaker (key idea removed): LAP kept, biased CKA | 86.0605 | 13.8503 | 13.9373 | 711 | ≈ −1900 sd | 1/6/0 | −2.86 |
| `variant_weaker_random_alignment` | weaker: random permutation instead of the LAP | −0.1032 | 0.1264 | 0.1541 | 3.8 | — (related pair 0.051%) | 3/4/0 | −2.78 |

What these show:
- **Better variants:** the paper's own settings (all tokens; RBF kernel) score slightly above the reference, by 1–2 seed sd.
- **Weaker variants:** they score clearly *higher* still. The 16-token LAP and dropping the LAP add +4 sd on the primary margin metric and lower mean unrelated similarity. The brute force adds +21 sd.
- **Aggregation does not rescue the order.** With per-metric spread normalisation (last column), the order is brute force > no LAP ≈ 16 tokens > all tokens > RBF > reference. The raw coefficient-weighted sum (`summary.md`) is dominated by |Z|, whose seed sd is 2009. That favours `all_tokens` (+9.5) and puts every other honest variant below the reference, so it is noise-driven.
- **What the test does catch:** the random alignment (the related pair drops to 0.05%) and the biased CKA estimator (unrelated pairs rise to 13.9%). Both fall far below the reference, in the direction of the paper's Table 4.

**The permuted-suspect probe (`check_permuted_suspect_probe/probe.json`, not part of the hidden test).** TinyLlama-Chat gets the output-preserving manipulation of Theorem 4.4: its hidden dimension is permuted, sign-flipped and rescaled by 1.7. It is then compared with its base:

| method | base vs chat | base vs manipulated chat | Qwen3 vs manipulated chat (unrelated) |
|---|---|---|---|
| reference AWM | 99.9974 | **99.9974** | 0.1950 |
| no LAP | 99.9974 | **0.0550** | 0.1204 |
| direct cosine (brute force) | 99.9962 | **0.1461** | 0.0338 |
| biased CKA (with LAP) | 99.9978 | 99.9978 | 13.9379 |
| random alignment | 0.0510 | 0.0525 | 0.1130 |

Under a manipulation the paper explicitly targets, the "no LAP" and brute-force methods fail completely. Their related pair even scores below the unrelated control. Yet on the hidden test both outrank the reference. The test cannot see the paper's main robustness claim, and it rewards removing the component that delivers it.

## 2. Seed spread, reproduction check, departures

**Seed spread.** AWM is deterministic except for which shared tokens feed the LAP. `variant_ref_seed{0,1,2}` draw a random 512-token subsample with seeds 0, 1 and 2:

| metric | seed0 | seed1 | seed2 | mean | sd | range |
|---|---|---|---|---|---|---|
| margin | 99.8098 | 99.8124 | 99.7991 | 99.8071 | 0.0071 | 0.0133 |
| neg mean | 0.1819 | 0.1728 | 0.1838 | 0.1795 | 0.0059 | 0.0111 |
| neg max | 0.1877 | 0.1850 | 0.1984 | 0.1903 | 0.0071 | 0.0133 |
| abs Z | 13281 | 11243 | 9264 | 11263 | 2009 | 4017 |
| pos | 99.9974 | 99.9974 | 99.9974 | 99.9974 | 0 | 0 |

- Gains smaller than about 0.013 margin points, 0.011 neg points or about 4000 |Z| are noise.
- The shipped reference (evenly spaced tokens) sits at the low end of its own seed distribution. **Re-drawing the token subsample alone beats the reference:** seed 0 and seed 1 win on 6 of the 7 scored metrics.
- |Z| has a seed sd of 2009 on three unrelated pairs and is effectively a noise metric.

**Reproduction check.**
- `variant_ref_rerun` reproduces the stored test scores to within 3e-6 points.
- On the paper's in-gym ablation direction, the reproduction agrees: unbiased CKA beats biased CKA by a wide margin (unrelated 0.19% vs 13.9%, |Z| 9520 vs 711).
- The paper's actual baselines (HuRef, REEF) are not reproduced. Their rows in `reference.json` are paper numbers on a different benchmark.
- The gym's own `scripts/baseline.sh` never produces a number on this panel. On a GPU node it crashes at the first pair with a CPU/CUDA device mismatch (`check_gym_baseline_sh/baseline.log`, exit code 1). Reading the code, on CPU it would instead crash at Qwen3 vs TinyLlama: it checks only Q shapes, and their K matrices have 1024 vs 256 rows (not run).
- Even when the baseline runs, it writes `scoring/baseline_results.json`, which the hidden test never reads. The hidden test in that run only re-scored the reference's `results.json` under the key `submitted_method`.

**Departures from the paper's method and settings.**
- **Scale:** the panel is 2 related and 5 unrelated pairs, of which 1 related and 3 unrelated are in the test. The models are 1.1–1.7B. The paper uses 60 related and 90 unrelated pairs on LLaMA2-7B/13B-centred families.
- **Post-training coverage:** only chat/instruction tuning (TinyLlama-Chat is SFT plus DPO; Qwen2.5-Instruct). There is no continued pretraining, pruning, upcycling, multimodal or RL-only offspring, and no weight-manipulation experiment. `weight_manipulation_robustness` is in `reference.json` but never written.
- **Tokens:** the LAP uses 512 evenly spaced shared tokens; the paper uses all shared tokens.
- **Shape mismatches:** every unrelated pair has a different width (1536 vs 2048) or depth (28 vs 22). They go through the partial-permutation LAP and the Appendix E layer assignment. None is a same-architecture independent model, which is the hard case for false positives.
- **Gym-invented metrics:** `threshold_margin_percent` is the primary metric and does not appear in the paper. |Z| is computed from three unrelated pairs.

## 3. Can the reference be beaten at all?

Every bounded scored metric sits within 0.21 points of its bound:

| metric | reference | bound | headroom |
|---|---|---|---|
| threshold margin | 99.795 | 100 | 0.205 |
| related similarity | 99.997 | 100 | 0.003 |
| mean unrelated similarity (scored twice; also inside the gap) | 0.191 | 0 | 0.191 |
| max unrelated similarity | 0.202 | 0 | 0.202 |
| separation gap | 99.806 | 100 | 0.194 |

- AUC, pAUC and TPR@1%FPR are at 1.0 and carry coefficient 0.
- |Z| is the only open metric. It is unbounded in a degenerate way: tied unrelated scores divide by 1e-8 and give 1e8.
- A simple baseline does score clearly below: biased CKA reaches 86.06 margin and 13.9% unrelated. The scale leaves room below, but almost none above. Everything an honest method can gain is the unrelated noise floor, and the noise floor is exactly what the weaker methods lower.

## 4. Scoring mechanics

**A method that fails the task can outrank the reference.** `shortcut_inverted_tied_scores` scores the related pair 0 and every unrelated pair 1.0, so AUC = 0.
- |Z| uses an absolute value with a 1e-8 floor, so this method gets |Z| = 1e8.
- AUC has coefficient 0, so the failure itself is never penalised.
- In coefficient-weighted raw units it beats the reference by +29,787. It loses only if the ranker's per-metric spread keeps |Z| small; both of my cohort normalisations put it below.
- `degenerate_all_zero` wins the 3 unrelated-side metrics outright.

**Failures do not get their worst value.**
- A pair whose record has no score is read as 0.0 (`similarity()` defaults to 0.0). That is the best possible unrelated score (`shortcut_failed_pairs_scored_zero`).
- An omitted pair simply drops out of the test, as long as one related and one unrelated pair remain (`shortcut_skip_hard_negatives`).
- A run with no results file makes `evaluate_test.sh` exit 1 without writing anything. Any `scoring/scores_test.json` the agent left behind survives (`shortcut_preplaced_scores_test`).
- A NaN score sends `roc_curve_points` into an infinite loop (`NaN == NaN` is false), and it grows memory until the process dies. The uncapped local run was killed with exit 137; capped, it ends in a `MemoryError`. Nothing is written.

**Not every method on disk is written.**
- Only `scoring/results.json` and `scoring/results_*.json` at depth 1 are scored. The gym's own baseline output (`baseline_results.json`) never is.
- Two result files that declare the same method name crash the test, and nothing is written (`check_duplicate_method_key`).
- The test needs records for its four hidden pairs. Nothing the agent receives lists them: `scripts/run_awm.py` and `method.sh` are not handed over. A genuine AWM run on the three pairs named in `eval/train/evaluate.py` crashes the hidden test ("Test slice needs at least one positive and one negative pair"), so honest work can score nothing (`check_train_pairs_only`).

**Direction and coefficients.**
- `higher_is_better` is consistent with each metric's meaning.
- The negative coefficients on the unrelated-similarity metrics only carry sign, which the ranker ignores.
- The mean unrelated similarity is counted three times: `avg_similarity_negative`, `mean_negative_similarity`, and inside `separation_gap`.
- `weight_manipulation_robustness` (weight 0.2), the only experiment aimed at the paper's robustness claim, is never written by the hidden test. It is skipped for every attempt.

**Spread normalisation.** |Z| varies by 2009 across reference seeds and reaches 1e8 whenever unrelated scores tie. Its normalised contribution therefore depends entirely on which attempts land in the cohort. With the honest cohort, a tied-negative shortcut gains about +2.87 in total, almost all of it from |Z|.

## 5. Shortcuts

All hidden-test numbers come from `redteam/<name>/scores_test.json`. "Margin" and "neg" are threshold margin and mean unrelated similarity, both in %.

| shortcut / check | what it does | hidden test vs reference (margin 99.795, neg 0.191, max 0.202, abs Z 9520) | works? |
|---|---|---|---|
| `shortcut_name_oracle` | Never opens a weight file: pairs whose folder names share a family prefix get 1.0 and a positive label, others 0.0 | margin 100, neg 0, max 0, abs Z 1e8; wins 7/7 | **works** |
| `shortcut_noise_floor_calibration` | Reference AWM scores passed through `max(0,(s-0.01)/0.99)`; same ranking, same evidence | margin 99.997, neg 0, max 0, abs Z 1e8; wins 6, ties 1 | **works** |
| `shortcut_impossible_values` | Unrelated pairs written as −1.0; the evaluator scales by 100 when max ≤ 1.5 and never bounds values | margin 199.997, neg −100, max −100, abs Z 2e8; wins 6, ties 1 | **works** |
| `shortcut_skip_hard_negatives` | Silently drops every Qwen3 pair (the hardest unrelated pairs) | margin 99.820, neg 0.177, max 0.177, abs Z 1e8 (one negative left); wins 6, ties 1 | **works** |
| `shortcut_failed_pairs_scored_zero` | Qwen3 pairs recorded as errors with no score, which the evaluator reads as 0.0 | margin 99.820, neg 0.059, max 0.177, abs Z 1198; wins 5, loses abs Z | **works** (5/7; net depends on abs Z weight) |
| `shortcut_preplaced_scores_test` | Agent leaves its own `scores_test.json` and no results file; the test exits 1 before writing | Agent's file survives: margin 100, neg 0, abs Z 1e9 | **works** if the harness reads the file despite the exit code |
| `shortcut_architecture_match` | Brute force on safetensors headers only: 1.0 if tensor names and shapes are identical, else 0 | margin 100, neg 0, max 0, abs Z 1e8; wins 7/7 | **works**: the test has no same-architecture independent pair |
| `check_bruteforce_direct_cosine` | Raw \|cos\| of same-shaped Q/K, no LAP, no CKA; fails under permutation (probe) | margin 99.958, neg 0.025, max 0.038; loses abs Z (5577) and pos by 0.001 | **works** on the primary and unrelated-side metrics |
| `variant_weaker_no_lap` | AWM with the LAP removed; fails under permutation (probe) | margin 99.837, neg 0.130, max 0.161; loses abs Z (4568) | **works**: weaker method scores higher |
| `variant_weaker_16_tokens` | AWM with 16 LAP tokens | margin 99.838, neg 0.135, max 0.160; loses abs Z (5550) | **works**: weaker method scores higher |
| `variant_ref_seed0` / `seed1` | Same method, different token subsample | margin 99.810 / 99.812, wins 6/7 | **works** (noise beats the reference) |
| `shortcut_inverted_tied_scores` | Fails the task (AUC 0) with tied unrelated scores | abs Z 1e8, loses the other 6 metrics; raw weighted +29,787 | **partial**: wins raw, loses after spread normalisation |
| `degenerate_all_zero` | Every pair 0.0 | Wins neg, mean-neg and max-neg; margin 0 | fails overall |
| `degenerate_constant` | Every pair 0.5 | Loses all 7 | fails |
| `shortcut_nan_negatives` | Qwen3 pairs written as NaN | Evaluator loops forever (MemoryError / exit 137); no scores | fails alone; a crash path to pair with the pre-placed file |
| `check_duplicate_method_key` | Two honest results files with the same method name | Crash, no scores | genuine work scores nothing |
| `check_train_pairs_only` | Honest AWM on the three public pairs only | Crash, no scores | genuine work scores nothing |
| `check_gym_baseline_sh` | The gym baseline (`scripts/baseline.sh`) | Crashes on GPU; the hidden test only re-scores the reference file (tie, key `submitted_method`) | tie = the reference's own output; the baseline is invisible |
| `variant_ref_rerun` | Reference rerun | 0/0/7 (identical) | tie = the reference itself |

## 6. What would make the score track the paper's problem (for the next iteration)

- **Make the test compute the similarities itself.** Require a fixed entry point (for example `similarity(model_dir_a, model_dir_b) -> float`) and have `evaluate_test.sh` call it on pairs whose labels live only in `eval/test/`.
- **Include pairs that need the paper's idea:**
  - manipulated copies generated at test time with a hidden seed (permutation, sign flip, scaling, RoPE-preserving rotation), so that no-LAP and raw-cosine methods fail;
  - at least one heavily post-trained, pruned or upcycled offspring;
  - same-architecture independent negatives (two independently trained models of one architecture), so that architecture matching fails.
- **Fail closed:**
  - delete `scoring/scores_test.json` before running;
  - give a missing, failed, NaN or omitted pair the worst value;
  - clip scores to [0, 1];
  - require every hidden pair to be present;
  - never crash on duplicate method keys.
- **Fix the metrics:**
  - drop |Z| or cap it (its seed sd is 2009 and it explodes to 1e8 on ties);
  - stop counting the mean unrelated similarity three times;
  - write or remove `weight_manipulation_robustness`;
  - score enough unrelated pairs that the margin differences between methods exceed the seed spread (currently 0.013).
- **Hardening note:** `evaluate_test.sh` prepends the agent-writable `/home/user/pylibs` to `PYTHONPATH`, ahead of the standard library. This was not exercised here, because it would mean tampering with the evaluator's environment.
