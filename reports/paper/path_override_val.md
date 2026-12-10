# Strong KG paths overriding the time-valid CF+KG (validation, 3,743 questions, E2)

Base: time-valid CF+KG, out-of-fold scores (folds of cf_kg_ltr_tune.py). Rule: the m candidates with the strongest path of kind K (score >= t) go into the top ten, first (top) or in the last places (insert). 80 rules plus no override; the rule is chosen by nested 5-fold CV on the folds of kg_match.fold_of (best HR@10, then NDCG@10, on the other 4 folds; ties: no override, then grid order). Differences: paired bootstrap (2,000, seed 2026).

Check: the base's top ten equals outputs/predictions/cf_kg_ltr_clean_kg_match_no_undated_cv_val.jsonl for 3743 of 3743 questions.
Path-score cuts (percentiles over all validation candidates with such a path): 1-hop: p50 6.25, p75 8.21, p90 10.2 (4,360 candidates); 1-hop or via artist: p50 0.679, p75 1.1, p90 5.92 (25,017 candidates).

| | HR@10 | NDCG@10 |
|---|---|---|
| base: time-valid CF+KG | 0.7347 | 0.4969 |
| nested choice of the rule (honest) | 0.7328 | 0.4963 |
| nested - base [95% CI] | -0.0019 [-0.0035, -0.0005] | -0.0005 [-0.0010, -0.0002] |

| outer fold | questions | rule chosen on the other 4 folds |
|---|---|---|
| 0 | 723 | no override (base) |
| 1 | 736 | no override (base) |
| 2 | 787 | 1-hop, score >= 8.21 (p75), at most 1, insert |
| 3 | 754 | no override (base) |
| 4 | 743 | 1-hop or via artist, score >= 0.679 (p50), at most 1, insert |

Chosen on all validation: no override (base).

Best 10 rules on all validation (chosen and scored on the same questions, so optimistic), and the Section 8 rule:

| rule | HR@10 | NDCG@10 | HR@10 - base [95% CI] | questions changed |
|---|---|---|---|---|
| no override (base) | 0.7347 | 0.4969 | +0.0000 [+0.0000, +0.0000] | 0 |
| 1-hop, score >= 10.2 (p90), at most 1, insert | 0.7347 | 0.4969 | +0.0000 [-0.0011, +0.0011] | 98 |
| 1-hop, score >= 10.2 (p90), at most 2, insert | 0.7347 | 0.4969 | +0.0000 [-0.0011, +0.0011] | 104 |
| 1-hop, score >= 10.2 (p90), at most 1, top | 0.7347 | 0.4911 | +0.0000 [-0.0011, +0.0011] | 266 |
| 1-hop, score >= 10.2 (p90), at most 2, top | 0.7347 | 0.4908 | +0.0000 [-0.0011, +0.0011] | 272 |
| 1-hop, score >= 6.25 (p50), at most 1, insert | 0.7344 | 0.4968 | -0.0003 [-0.0024, +0.0019] | 505 |
| 1-hop, score >= 8.21 (p75), at most 1, insert | 0.7344 | 0.4968 | -0.0003 [-0.0021, +0.0016] | 271 |
| 1-hop or via artist, score >= 5.92 (p90), at most 1, insert | 0.7344 | 0.4968 | -0.0003 [-0.0024, +0.0019] | 562 |
| 1-hop, score >= 10.2 (p90), at most 3, insert | 0.7344 | 0.4968 | -0.0003 [-0.0016, +0.0008] | 105 |
| 1-hop, score >= 10.2 (p90), at most 5, insert | 0.7344 | 0.4968 | -0.0003 [-0.0016, +0.0008] | 105 |
| 1-hop or via artist, score any, at most 10, top (Section 8) | 0.5912 | 0.3227 | -0.1435 [-0.1568, -0.1309] | 3385 |

HR@10 by the kind of the answer's best stored path:

| answer's best path | n | base | chosen on all val | Section 8 rule | KG-only | chosen - base [95% CI] | Section 8 - base [95% CI] |
|---|---|---|---|---|---|---|---|
| 1-hop | 391 | 0.957 | 0.957 | 1.000 | 1.000 | +0.000 [+0.000, +0.000] | +0.043 [+0.026, +0.064] |
| via artist | 542 | 0.836 | 0.836 | 0.926 | 0.878 | +0.000 [+0.000, +0.000] | +0.090 [+0.057, +0.125] |
| via label | 784 | 0.776 | 0.776 | 0.545 | 0.505 | +0.000 [+0.000, +0.000] | -0.231 [-0.260, -0.202] |
| no path | 2,026 | 0.649 | 0.649 | 0.441 | 0.016 | +0.000 [+0.000, +0.000] | -0.208 [-0.226, -0.191] |

Rule chosen on all validation vs. base: 0 answers gained, 0 lost.
