# CF+KG clean: fully nested choice of the setting

Nested 5-fold cross-validation on validation (README 3.6). Each question is scored by a setting chosen on the other 4 folds. Folds: kg_match.fold_of.

| outer fold | questions | setting chosen on the other 4 folds | same as now |
|---|---|---|---|
| 0 | 723 | init_scale=0.0 | **no** |
| 1 | 736 | init_scale=0.0 | **no** |
| 2 | 787 | init_scale=0.0 | **no** |
| 3 | 754 | init_scale=0.0 | **no** |
| 4 | 743 | init_scale=0.0 | **no** |

Current setting: current. Chosen on all validation: init_scale=0.0 (**differs from now**).

| | HR@10 | NDCG@10 |
|---|---|---|
| nested (honest) | 0.7243 | 0.4913 |
| current setting, same questions | 0.7272 | 0.4894 |
| nested - current [95% CI] | -0.0029 [-0.0091, 0.0029] | +0.0019 [-0.0023, 0.006] |

Check: kg_match feature code 14d2565a415c7782 matches the committed models.
Check: feature names of every version match reports/cf_kg_ltr_tuning_val.json.
Check: B4's scores give HR@10 0.7160 / NDCG@10 0.4798 (committed 0.716 / 0.4798).

Upstream settings of each outer fold (chosen on the same other 4 folds by items 1-5; the features of that fold were rebuilt with them):

- fold 0: paths 50, 200, hand-set, 5
- fold 1: paths 50, 500, uniform, 2
- fold 2: paths 50, 200, hand-set, 3
- fold 3: current
- fold 4: paths 50, 500, uniform, 2
- all validation: current

Read from: B4: reports\nested\b4_val.json; hub thresholds and paths: reports\nested\kg_only_val.json.

| | HR@10 | NDCG@10 | HR@10 vs B4 [95% CI] | NDCG@10 vs B4 [95% CI] |
|---|---|---|---|---|
| B4 | 0.7160 | 0.4798 | — | — |
| current setting and upstream (plain 5-fold, folds of kg_match.fold_of) | 0.7272 | 0.4894 | +0.0112 [0.0048, 0.0174] | +0.0097 [0.005, 0.0144] |
| fully nested | 0.7243 | 0.4913 | +0.0083 [0.0005, 0.0158] | +0.0116 [0.0064, 0.0165] |

Every setting with the upstream settings chosen on all validation (current), plain 5-fold out of fold (the final setting is chosen from this table; the differences are the rejected alternatives). Trees per outer fold come from early stopping:

5-fold cross-validation of every setting. The final setting is the one with the best pooled score (NDCG@10 out of fold; README 3.6). Pooled = the 5 folds' questions together; per fold = mean ± sd of the 5 fold means.

| setting | HR@10 pooled | HR@10 per fold | NDCG@10 pooled | NDCG@10 per fold | |
|---|---|---|---|---|---|
| init_scale=0.0 (trees 27, 361, 125, 151, 184) | 0.7288 | 0.7290 ± 0.0157 | 0.4954 | 0.4957 ± 0.0150 | **final** |
| num_leaves=7 (trees 165, 178, 241, 248, 135) | 0.7275 | 0.7275 ± 0.0099 | 0.4921 | 0.4923 ± 0.0179 |  |
| min_data_in_leaf=500 (trees 77, 115, 123, 98, 160) | 0.7251 | 0.7253 ± 0.0136 | 0.4907 | 0.4909 ± 0.0145 |  |
| current (trees 80, 112, 115, 144, 19) | 0.7272 | 0.7274 ± 0.0121 | 0.4894 | 0.4897 ± 0.0190 | current |
| lambdarank_truncation_level=50 (trees 147, 98, 126, 88, 21) | 0.7240 | 0.7241 ± 0.0101 | 0.4892 | 0.4894 ± 0.0183 |  |
| lambdarank_truncation_level=10 (trees 65, 139, 151, 85, 46) | 0.7240 | 0.7242 ± 0.0098 | 0.4890 | 0.4892 ± 0.0170 |  |
| min_data_in_leaf=50 (trees 52, 165, 132, 175, 23) | 0.7256 | 0.7257 ± 0.0120 | 0.4887 | 0.4889 ± 0.0171 |  |
| num_leaves=31 (trees 83, 99, 18, 66, 2) | 0.7171 | 0.7173 ± 0.0140 | 0.4847 | 0.4850 ± 0.0194 |  |
| init_scale=8.0 (trees 183, 121, 35, 49, 3) | 0.7165 | 0.7168 ± 0.0130 | 0.4802 | 0.4805 ± 0.0185 |  |
