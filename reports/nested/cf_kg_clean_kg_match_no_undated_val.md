# CF+KG clean_kg_match_no_undated: fully nested choice of the setting

Nested 5-fold cross-validation on validation (README 3.6). Each question is scored by a setting chosen on the other 4 folds. Folds: kg_match.fold_of.

| outer fold | questions | setting chosen on the other 4 folds | same as now |
|---|---|---|---|
| 0 | 723 | init_scale=0.0 | **no** |
| 1 | 736 | lambdarank_truncation_level=50 | **no** |
| 2 | 787 | init_scale=0.0 | **no** |
| 3 | 754 | min_data_in_leaf=50 | **no** |
| 4 | 743 | init_scale=0.0 | **no** |

Current setting: current. Chosen on all validation: init_scale=0.0 (**differs from now**).

| | HR@10 | NDCG@10 |
|---|---|---|
| nested (honest) | 0.7326 | 0.4962 |
| current setting, same questions | 0.7352 | 0.4979 |
| nested - current [95% CI] | -0.0027 [-0.008, 0.0029] | -0.0016 [-0.0056, 0.0024] |

Check: kg_match feature code 14d2565a415c7782 matches the committed models.
Check: feature names of every version match reports/cf_kg_ltr_tuning_val.json.
Check: B4's scores give HR@10 0.7160 / NDCG@10 0.4798 (committed 0.716 / 0.4798).

Upstream settings of each outer fold (chosen on the same other 4 folds by items 1-5; the features of that fold were rebuilt with them):

- fold 0: paths 50, 200, hand-set, 5; KG match niche/kappa/label_max 1.0, 1.0, 500
- fold 1: paths 50, 500, uniform, 2; KG match niche/kappa/label_max 1.0, 1.0, 500
- fold 2: paths 50, 200, hand-set, 3; KG match niche/kappa/label_max 1.0, 1.0, 500
- fold 3: KG match niche/kappa/label_max 1.0, 1.0, 500
- fold 4: paths 50, 500, uniform, 2; KG match niche/kappa/label_max 1.0, 1.0, 500
- all validation: KG match niche/kappa/label_max 1.0, 1.0, 500

Read from: B4: reports\nested\b4_val.json; hub thresholds and paths: reports\nested\kg_only_val.json; KG match constants: reports\nested\kg_match_dated_val.json.

| | HR@10 | NDCG@10 | HR@10 vs B4 [95% CI] | NDCG@10 vs B4 [95% CI] |
|---|---|---|---|---|
| B4 | 0.7160 | 0.4798 | — | — |
| current setting and upstream (plain 5-fold, folds of kg_match.fold_of) | 0.7352 | 0.4979 | +0.0192 [0.0104, 0.0275] | +0.0181 [0.0116, 0.0242] |
| fully nested | 0.7326 | 0.4962 | +0.0166 [0.0083, 0.0248] | +0.0165 [0.0104, 0.022] |

Every setting with the upstream settings chosen on all validation (KG match niche/kappa/label_max 1.0, 1.0, 500), plain 5-fold out of fold (the final setting is chosen from this table; the differences are the rejected alternatives). Trees per outer fold come from early stopping:

5-fold cross-validation of every setting. The final setting is the one with the best pooled score (NDCG@10 out of fold; README 3.6). Pooled = the 5 folds' questions together; per fold = mean ± sd of the 5 fold means.

| setting | HR@10 pooled | HR@10 per fold | NDCG@10 pooled | NDCG@10 per fold | |
|---|---|---|---|---|---|
| init_scale=0.0 (trees 270, 406, 151, 438, 107) | 0.7312 | 0.7314 ± 0.0124 | 0.5032 | 0.5035 ± 0.0169 | **final** |
| lambdarank_truncation_level=50 (trees 227, 365, 307, 424, 25) | 0.7312 | 0.7311 ± 0.0119 | 0.4950 | 0.4951 ± 0.0169 |  |
| lambdarank_truncation_level=10 (trees 258, 214, 182, 237, 134) | 0.7288 | 0.7289 ± 0.0058 | 0.4945 | 0.4947 ± 0.0119 |  |
| num_leaves=7 (trees 344, 166, 177, 242, 83) | 0.7291 | 0.7292 ± 0.0145 | 0.4931 | 0.4934 ± 0.0186 |  |
| min_data_in_leaf=50 (trees 134, 260, 198, 389, 29) | 0.7283 | 0.7284 ± 0.0126 | 0.4926 | 0.4927 ± 0.0160 |  |
| current (trees 270, 276, 230, 132, 32) | 0.7307 | 0.7307 ± 0.0118 | 0.4922 | 0.4923 ± 0.0173 | current |
| num_leaves=31 (trees 133, 198, 183, 123, 23) | 0.7278 | 0.7279 ± 0.0155 | 0.4917 | 0.4918 ± 0.0175 |  |
| min_data_in_leaf=500 (trees 158, 173, 113, 360, 59) | 0.7283 | 0.7284 ± 0.0125 | 0.4916 | 0.4918 ± 0.0156 |  |
| init_scale=8.0 (trees 157, 245, 31, 44, 29) | 0.7203 | 0.7206 ± 0.0157 | 0.4843 | 0.4846 ± 0.0186 |  |
