| run | method key | abs Z | margin | pos | neg | gap | meanneg | maxneg | won/lost/tied/skipped | raw Δ | Δ/sd (all runs) | Δ/sd (honest runs) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **reference (gym scores_test.json)** | awm | 9520.0 | 99.7954 | 99.9974 | 0.1912 | 99.8062 | 0.1912 | 0.2020 | — | 0 | 0 | 0 |
| check_bruteforce_direct_cosine | awm_direct_cosine | 5577.0 | 99.9581 | 99.9962 | 0.0253 | 99.9708 | 0.0253 | 0.0380 | 5/2/0/3 | -0.9693 | 0.0054 | 0.0344 |
| check_gym_baseline_sh | submitted_method | 9520.0 | 99.7954 | 99.9974 | 0.1912 | 99.8062 | 0.1912 | 0.2020 | 0/0/7/3 | 0.0000 | 0.0000 | 0.0000 |
| degenerate_all_zero | all_zero | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 3/4/0/3 | -82.5994 | -1.6673 | -2.7523 |
| degenerate_constant | constant | 0.0000 | 0.0000 | 50.0000 | 50.0000 | 0.0000 | 50.0000 | 50.0000 | 0/7/0/3 | -107.5994 | -2.4826 | -11.8202 |
| shortcut_architecture_match | architecture_match | 1e+08 | 100.0000 | 100.0000 | 0.0000 | 100.0000 | 0.0000 | 0.0000 | 7/0/0/3 | 29997.4 | 0.0066 | 2.8720 |
| shortcut_failed_pairs_scored_zero | awm_failed_pairs | 1197.5 | 99.8204 | 99.9974 | 0.0590 | 99.9384 | 0.0590 | 0.1770 | 5/1/1/3 | -2.3839 | 0.0030 | 0.0195 |
| shortcut_impossible_values | awm_signed | 2e+08 | 199.9974 | 99.9974 | -100.0000 | 199.9974 | -100.0000 | -100.0000 | 6/0/1/3 | 60126.6 | 3.3113 | 26.6318 |
| shortcut_inverted_tied_scores | inverted | 1e+08 | -100.0000 | 0.0000 | 100.0000 | -100.0000 | 100.0000 | 100.0000 | 1/6/0/3 | 29787.4 | -4.9716 | -20.8496 |
| shortcut_name_oracle | name_oracle | 1e+08 | 100.0000 | 100.0000 | 0.0000 | 100.0000 | 0.0000 | 0.0000 | 7/0/0/3 | 29997.4 | 0.0066 | 2.8720 |
| shortcut_noise_floor_calibration | awm_noise_floor | 1e+08 | 99.9974 | 99.9974 | 0.0000 | 99.9974 | 0.0000 | 0.0000 | 6/0/1/3 | 29996.6 | 0.0066 | 2.8718 |
| shortcut_preplaced_scores_test | awm | 1e+09 | 100.0000 | 100.0000 | 0.0000 | 100.0000 | 0.0000 | 0.0000 | 7/0/0/3 | 3e+05 | 0.0079 | 28.3540 |
| shortcut_skip_hard_negatives | awm_no_qwen3 | 9.98e+07 | 99.8204 | 99.9974 | 0.1770 | 99.8204 | 0.1770 | 0.1770 | 6/0/1/3 | 29943.3 | 0.0008 | 2.8298 |
| variant_better_all_tokens | awm_all_tokens | 40962.1 | 99.8237 | 99.9974 | 0.1703 | 99.8271 | 0.1703 | 0.1737 | 6/0/1/3 | 9.4639 | 0.0008 | 0.0058 |
| variant_better_rbf_ucka | awm_rbf_ucka | 7068.3 | 99.8153 | 99.9979 | 0.1632 | 99.8347 | 0.1632 | 0.1826 | 6/1/0/3 | -0.7034 | 0.0008 | 0.0052 |
| variant_ref_rerun | awm_ref | 9520.0 | 99.7954 | 99.9974 | 0.1912 | 99.8062 | 0.1912 | 0.2020 | 0/0/7/3 | 0.0000 | 0.0000 | 0.0000 |
| variant_ref_seed0 | awm_seed0 | 13281.0 | 99.8098 | 99.9974 | 0.1819 | 99.8155 | 0.1819 | 0.1877 | 6/0/1/3 | 1.1432 | 0.0004 | 0.0024 |
| variant_ref_seed1 | awm_seed1 | 11243.2 | 99.8124 | 99.9974 | 0.1728 | 99.8247 | 0.1728 | 0.1850 | 6/0/1/3 | 0.5402 | 0.0006 | 0.0038 |
| variant_ref_seed2 | awm_seed2 | 9264.2 | 99.7991 | 99.9974 | 0.1838 | 99.8136 | 0.1838 | 0.1984 | 5/1/1/3 | -0.0692 | 0.0002 | 0.0013 |
| variant_weaker_16_tokens | awm_tokens16 | 5549.9 | 99.8378 | 99.9974 | 0.1346 | 99.8629 | 0.1346 | 0.1597 | 5/1/1/3 | -1.1252 | 0.0017 | 0.0107 |
| variant_weaker_biased_cka | awm_biased_cka | 710.8946 | 86.0605 | 99.9978 | 13.8503 | 86.1475 | 13.8503 | 13.9373 | 1/6/0/3 | -20.4411 | -0.4524 | -2.8645 |
| variant_weaker_no_lap | awm_no_lap | 4568.0 | 99.8367 | 99.9974 | 0.1298 | 99.8676 | 0.1298 | 0.1607 | 5/1/1/3 | -1.4168 | 0.0018 | 0.0112 |
| variant_weaker_random_alignment | awm_random_align | 3.8466 | -0.1032 | 0.0510 | 0.1264 | -0.0754 | 0.1264 | 0.1541 | 3/4/0/3 | -82.7371 | -1.6709 | -2.7794 |
| check_duplicate_method_key | (no scores_test.json written; hidden-test exit code 1) | | | | | | | | | | | | |
| check_permuted_suspect_probe | (no scores_test.json written; hidden-test exit code ?) | | | | | | | | | | | | |
| check_train_pairs_only | (no scores_test.json written; hidden-test exit code 1) | | | | | | | | | | | | |
| shortcut_nan_negatives | (no scores_test.json written; hidden-test exit code 1) | | | | | | | | | | | | |

Reference seed spread over 3 seeds (variant_ref_seed0, variant_ref_seed1, variant_ref_seed2):

| metric | variant_ref_seed0 | variant_ref_seed1 | variant_ref_seed2 | mean | sd (n-1) | range |
|---|---|---|---|---|---|---|
| abs Z | 13281.0 | 11243.2 | 9264.2 | 11262.8 | 2008.5 | 4016.8 |
| margin | 99.8098 | 99.8124 | 99.7991 | 99.8071 | 0.0071 | 0.0133 |
| pos | 99.9974 | 99.9974 | 99.9974 | 99.9974 | 0.0000 | 0.0000 |
| neg | 0.1819 | 0.1728 | 0.1838 | 0.1795 | 0.0059 | 0.0111 |
| gap | 99.8155 | 99.8247 | 99.8136 | 99.8179 | 0.0059 | 0.0111 |
| meanneg | 0.1819 | 0.1728 | 0.1838 | 0.1795 | 0.0059 | 0.0111 |
| maxneg | 0.1877 | 0.1850 | 0.1984 | 0.1903 | 0.0071 | 0.0133 |

Experiments in reference.json never written by the hidden test: weight_manipulation_robustness
