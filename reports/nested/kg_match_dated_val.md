# KG match time-valid (6 dated features): nested choice of the setting and the number of trees

Nested 5-fold cross-validation on validation (README 3.6). Each question is scored by a setting chosen on the other 4 folds. Folds: kg_match.fold_of.

| outer fold | questions | setting chosen on the other 4 folds | same as now |
|---|---|---|---|
| 0 | 723 | niche=1.0, 400 | **no** |
| 1 | 736 | niche=1.0, 400 | **no** |
| 2 | 787 | niche=1.0, 200 | **no** |
| 3 | 754 | niche=1.0, 300 | **no** |
| 4 | 743 | niche=1.0, 400 | **no** |

Current setting: current, 300. Chosen on all validation: niche=1.0, 400 (**differs from now**).

| | HR@10 | NDCG@10 |
|---|---|---|
| nested (honest) | 0.4555 | 0.3060 |
| current setting, same questions | 0.4451 | 0.2988 |
| nested - current [95% CI] | +0.0104 [0.0029, 0.0182] | +0.0073 [0.003, 0.0116] |

A setting here is the setting plus its number of trees: 'same as now' needs both to match.

Current = current settings, trees chosen on all validation (not nested).

Features: link_direct, link_via_artist, link_via_label, script_own, script_nb, script_lab.

Every setting with its best number of trees, plain 5-fold out of fold (the final setting is chosen from this table; the differences are the rejected alternatives):

5-fold cross-validation of every setting. The final setting is the one with the best pooled score (NDCG@10 out of fold, ties: fewer trees; the number of trees is chosen the same way; README 3.6). Pooled = the 5 folds' questions together; per fold = mean ± sd of the 5 fold means.

| setting | HR@10 pooled | HR@10 per fold | NDCG@10 pooled | NDCG@10 per fold | |
|---|---|---|---|---|---|
| niche=1.0, 400 trees | 0.4552 | 0.4553 ± 0.0085 | 0.3062 | 0.3062 ± 0.0080 | **final** |
| lambdarank_truncation_level=50, 500 trees | 0.4488 | 0.4490 ± 0.0109 | 0.3009 | 0.3010 ± 0.0086 |  |
| num_leaves=31, 400 trees | 0.4470 | 0.4470 ± 0.0118 | 0.2994 | 0.2996 ± 0.0097 |  |
| kappa=2.0, 500 trees | 0.4478 | 0.4478 ± 0.0106 | 0.2993 | 0.2994 ± 0.0090 |  |
| min_data_in_leaf=50, 300 trees | 0.4462 | 0.4462 ± 0.0144 | 0.2990 | 0.2991 ± 0.0105 |  |
| current, 300 trees | 0.4451 | 0.4451 ± 0.0135 | 0.2988 | 0.2989 ± 0.0099 | current |
| label_max=2000, 150 trees | 0.4462 | 0.4461 ± 0.0156 | 0.2987 | 0.2988 ± 0.0110 |  |
| lambdarank_truncation_level=10, 200 trees | 0.4424 | 0.4424 ± 0.0089 | 0.2984 | 0.2985 ± 0.0089 |  |
| kappa=0.5, 400 trees | 0.4443 | 0.4443 ± 0.0130 | 0.2983 | 0.2984 ± 0.0102 |  |
| min_data_in_leaf=500, 150 trees | 0.4440 | 0.4439 ± 0.0121 | 0.2982 | 0.2983 ± 0.0102 |  |
| num_leaves=7, 300 trees | 0.4435 | 0.4435 ± 0.0125 | 0.2979 | 0.2980 ± 0.0099 |  |
| label_max=200, 500 trees | 0.4411 | 0.4412 ± 0.0136 | 0.2967 | 0.2968 ± 0.0093 |  |
| niche=0.25, 600 trees | 0.4285 | 0.4286 ± 0.0135 | 0.2826 | 0.2828 ± 0.0112 |  |
| niche=0.0, 300 trees | 0.4037 | 0.4037 ± 0.0134 | 0.2582 | 0.2583 ± 0.0119 |  |
