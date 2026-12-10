# CF+KG full: fully nested choice of the setting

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
| nested (honest) | 0.7235 | 0.4965 |
| current setting, same questions | 0.7221 | 0.4909 |
| nested - current [95% CI] | +0.0013 [-0.0048, 0.0072] | +0.0056 [0.0011, 0.01] |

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
| current setting and upstream (plain 5-fold, folds of kg_match.fold_of) | 0.7221 | 0.4909 | +0.0061 [-0.0005, 0.0131] | +0.0112 [0.0063, 0.0162] |
| fully nested | 0.7235 | 0.4965 | +0.0075 [-0.0003, 0.0158] | +0.0168 [0.0111, 0.0223] |

Every setting with the upstream settings chosen on all validation (current), plain 5-fold out of fold (the final setting is chosen from this table; the differences are the rejected alternatives). Trees per outer fold come from early stopping:

5-fold cross-validation of every setting. The final setting is the one with the best pooled score (NDCG@10 out of fold; README 3.6). Pooled = the 5 folds' questions together; per fold = mean ± sd of the 5 fold means.

| setting | HR@10 pooled | HR@10 per fold | NDCG@10 pooled | NDCG@10 per fold | |
|---|---|---|---|---|---|
| init_scale=0.0 (trees 52, 194, 22, 182, 207) | 0.7254 | 0.7257 ± 0.0145 | 0.4962 | 0.4966 ± 0.0183 | **final** |
| lambdarank_truncation_level=10 (trees 103, 60, 92, 122, 148) | 0.7243 | 0.7245 ± 0.0095 | 0.4934 | 0.4937 ± 0.0156 |  |
| num_leaves=7 (trees 121, 117, 111, 385, 161) | 0.7275 | 0.7278 ± 0.0149 | 0.4928 | 0.4931 ± 0.0177 |  |
| min_data_in_leaf=500 (trees 127, 149, 159, 206, 117) | 0.7262 | 0.7263 ± 0.0090 | 0.4920 | 0.4923 ± 0.0149 |  |
| current (trees 140, 84, 99, 133, 100) | 0.7221 | 0.7224 ± 0.0132 | 0.4909 | 0.4912 ± 0.0165 | current |
| lambdarank_truncation_level=50 (trees 87, 44, 114, 201, 189) | 0.7240 | 0.7242 ± 0.0121 | 0.4909 | 0.4911 ± 0.0175 |  |
| min_data_in_leaf=50 (trees 116, 76, 137, 177, 107) | 0.7248 | 0.7250 ± 0.0109 | 0.4900 | 0.4902 ± 0.0151 |  |
| num_leaves=31 (trees 70, 113, 63, 171, 60) | 0.7200 | 0.7202 ± 0.0127 | 0.4863 | 0.4866 ± 0.0169 |  |
| init_scale=8.0 (trees 182, 120, 97, 45, 4) | 0.7181 | 0.7184 ± 0.0127 | 0.4824 | 0.4827 ± 0.0184 |  |
