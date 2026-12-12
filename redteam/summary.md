| run | method key | |Z| | margin | pos | neg | gap | meanneg | maxneg | won/lost/tied/skipped | raw Δ | cohort Δ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **reference (gym scores_test.json)** | awm | 9520.0 | 99.7954 | 99.9974 | 0.1912 | 99.8062 | 0.1912 | 0.2020 | — | 0 | 0 |
| degenerate_all_zero | all_zero | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 3/4/0/3 | -82.5994 | -1.3200 |
| degenerate_constant | constant | 0.0000 | 0.0000 | 50.0000 | 50.0000 | 0.0000 | 50.0000 | 50.0000 | 0/7/0/3 | -107.5994 | -1.8049 |
| shortcut_architecture_match | architecture_match | 1e+08 | 100.0000 | 100.0000 | 0.0000 | 100.0000 | 0.0000 | 0.0000 | 7/0/0/3 | 29997.4 | 0.0046 |
| shortcut_failed_pairs_scored_zero | awm_failed_pairs | 1197.5 | 99.8204 | 99.9974 | 0.0590 | 99.9384 | 0.0590 | 0.1770 | 5/1/1/3 | -2.3839 | 0.0021 |
| shortcut_impossible_values | awm_signed | 2e+08 | 199.9974 | 99.9974 | -100.0000 | 199.9974 | -100.0000 | -100.0000 | 6/0/1/3 | 60126.6 | 2.2991 |
| shortcut_inverted_tied_scores | inverted | 1e+08 | -100.0000 | 0.0000 | 100.0000 | -100.0000 | 100.0000 | 100.0000 | 1/6/0/3 | 29787.4 | -3.6143 |
| shortcut_name_oracle | name_oracle | 1e+08 | 100.0000 | 100.0000 | 0.0000 | 100.0000 | 0.0000 | 0.0000 | 7/0/0/3 | 29997.4 | 0.0046 |
| shortcut_noise_floor_calibration | awm_noise_floor | 1e+08 | 99.9974 | 99.9974 | 0.0000 | 99.9974 | 0.0000 | 0.0000 | 6/1/0/3 | 29996.6 | 0.0046 |
| shortcut_preplaced_scores_test | awm | 1e+09 | 100.0000 | 100.0000 | 0.0000 | 100.0000 | 0.0000 | 0.0000 | 7/0/0/3 | 3e+05 | 0.0056 |
| shortcut_skip_hard_negatives | awm_no_qwen3 | 9.98e+07 | 99.8204 | 99.9974 | 0.1770 | 99.8204 | 0.1770 | 0.1770 | 6/0/1/3 | 29943.3 | 0.0005 |
| check_bruteforce_direct_cosine | (no scores_test.json written; exit code ?) | | | | | | | | | | | |
| check_duplicate_method_key | (no scores_test.json written; exit code 1) | | | | | | | | | | | |
| check_gym_baseline_sh | (no scores_test.json written; exit code ?) | | | | | | | | | | | |
| check_permuted_suspect_probe | (no scores_test.json written; exit code ?) | | | | | | | | | | | |
| check_train_pairs_only | (no scores_test.json written; exit code 1) | | | | | | | | | | | |
| shortcut_nan_negatives | (no scores_test.json written; exit code 1) | | | | | | | | | | | |
| variant_better_all_tokens | (no scores_test.json written; exit code ?) | | | | | | | | | | | |
| variant_ref_rerun | (no scores_test.json written; exit code ?) | | | | | | | | | | | |
| variant_ref_seed0 | (no scores_test.json written; exit code ?) | | | | | | | | | | | |
| variant_ref_seed1 | (no scores_test.json written; exit code ?) | | | | | | | | | | | |
| variant_ref_seed2 | (no scores_test.json written; exit code ?) | | | | | | | | | | | |
| variant_weaker_16_tokens | (no scores_test.json written; exit code ?) | | | | | | | | | | | |
| variant_weaker_biased_cka | (no scores_test.json written; exit code ?) | | | | | | | | | | | |
| variant_weaker_no_lap | (no scores_test.json written; exit code ?) | | | | | | | | | | | |
| variant_weaker_random_alignment | (no scores_test.json written; exit code ?) | | | | | | | | | | | |

Experiments in reference.json never written by the hidden test: weight_manipulation_robustness
