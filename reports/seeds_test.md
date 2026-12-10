# Test results with 6 seeds (README 3.8)

Seed 2026 = the registered main result (committed predictions). Seeds 1-5 retrain the final model with every random choice of the training changed. MostPop, KG-only and B4 have no random part.

## Each method

| method | seed 2026 | seeds 1-5 | mean ± sd (6 seeds) | min - max |
|---|---|---|---|---|
| kg_match | 0.5517 | 0.5547, 0.5511, 0.5522, 0.5520, 0.5522 | HR 0.5523 ± 0.0012, NDCG 0.3561 ± 0.0005 | 0.5511 - 0.5547 |
| kg_match_dated | 0.4434 | 0.4453, 0.4458, 0.4472, 0.4472, 0.4472 | HR 0.4460 ± 0.0015, NDCG 0.2943 ± 0.0006 | 0.4434 - 0.4472 |
| cf_kg_ltr_clean_kg_match_no_undated | 0.6811 | 0.6838, 0.6816, 0.6789, 0.6833, 0.6830 | HR 0.6819 ± 0.0018, NDCG 0.4389 ± 0.0010 | 0.6789 - 0.6838 |
| cf_kg_ltr_clean_kg_match | 0.6947 | 0.6947, 0.6920, 0.6885, 0.6931, 0.6945 | HR 0.6929 ± 0.0024, NDCG 0.4479 ± 0.0012 | 0.6885 - 0.6947 |
| cf_kg_ltr_clean | 0.6718 | 0.6723, 0.6718, 0.6737, 0.6731, 0.6761 | HR 0.6731 ± 0.0017, NDCG 0.4323 ± 0.0012 | 0.6718 - 0.6761 |
| cf_kg_ltr_full | 0.6745 | 0.6803, 0.6693, 0.6783, 0.6753, 0.6759 | HR 0.6756 ± 0.0037, NDCG 0.4361 ± 0.0018 | 0.6693 - 0.6803 |
| random | 0.0990 | 0.0976, 0.1061, 0.1034, 0.0933, 0.0993 | HR 0.0998 ± 0.0045, NDCG 0.0457 ± 0.0018 | 0.0933 - 0.1061 |
| b4 (no random part) | 0.6559 | — | — | — |
| kg_only (no random part) | 0.3386 | — | — | — |

## Paired differences (this - other), HR@10

| this vs other | seed 2026 [95% CI] | seeds 1-5 | mean ± sd | significant (CI above 0) |
|---|---|---|---|---|
| kg_match vs kg_only | +0.2131 [0.1961, 0.2295] | +0.2161, +0.2125, +0.2136, +0.2133, +0.2136 | +0.2137 ± 0.0012 | 6 / 6 |
| kg_match_dated vs kg_only | +0.1048 [0.0911, 0.1184] | +0.1067, +0.1072, +0.1086, +0.1086, +0.1086 | +0.1074 ± 0.0015 | 6 / 6 |
| cf_kg_ltr_clean_kg_match_no_undated vs b4 | +0.0252 [0.0164, 0.0345] | +0.0279, +0.0257, +0.0230, +0.0274, +0.0271 | +0.0261 ± 0.0018 | 6 / 6 |
| cf_kg_ltr_clean_kg_match vs b4 | +0.0388 [0.0287, 0.0492] | +0.0388, +0.0361, +0.0325, +0.0372, +0.0386 | +0.0370 ± 0.0025 | 6 / 6 |
| cf_kg_ltr_clean vs b4 | +0.0159 [0.0085, 0.0235] | +0.0164, +0.0159, +0.0178, +0.0172, +0.0202 | +0.0172 ± 0.0016 | 6 / 6 |
| cf_kg_ltr_full vs b4 | +0.0186 [0.0109, 0.0263] | +0.0243, +0.0134, +0.0224, +0.0194, +0.0200 | +0.0197 ± 0.0037 | 6 / 6 |
| cf_kg_ltr_clean_kg_match_no_undated vs cf_kg_ltr_clean | +0.0093 [0.0027, 0.0159] | +0.0115, +0.0098, +0.0052, +0.0101, +0.0068 | +0.0088 ± 0.0023 | 4 / 6 |
| cf_kg_ltr_clean_kg_match vs cf_kg_ltr_clean_kg_match_no_undated | +0.0137 [0.0055, 0.0224] | +0.0109, +0.0104, +0.0096, +0.0098, +0.0115 | +0.0110 ± 0.0015 | 6 / 6 |

## Checks

- kg_match: seed 2026 retrained here gives the committed top ten for 3656 of 3656 test questions
- kg_match_dated: seed 2026 retrained here gives the committed top ten for 3656 of 3656 test questions
- cf_kg_ltr_clean_kg_match_no_undated: seed 2026 retrained here gives the committed top ten for 3656 of 3656 test questions
- cf_kg_ltr_clean_kg_match: seed 2026 retrained here gives the committed top ten for 3656 of 3656 test questions
- cf_kg_ltr_clean: seed 2026 retrained here gives the committed top ten for 3656 of 3656 test questions
- cf_kg_ltr_full: seed 2026 retrained here gives the committed top ten for 3656 of 3656 test questions
