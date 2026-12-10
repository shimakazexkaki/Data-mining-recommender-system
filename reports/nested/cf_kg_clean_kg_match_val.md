# CF+KG clean_kg_match: fully nested choice of the setting

Nested 5-fold cross-validation on validation (README 3.6). Each question is scored by a setting chosen on the other 4 folds. Folds: kg_match.fold_of.

| outer fold | questions | setting chosen on the other 4 folds | same as now |
|---|---|---|---|
| 0 | 723 | init_scale=0.0 | **no** |
| 1 | 736 | lambdarank_truncation_level=50 | **no** |
| 2 | 787 | init_scale=0.0 | **no** |
| 3 | 754 | init_scale=0.0 | **no** |
| 4 | 743 | min_data_in_leaf=500 | **no** |

Current setting: current. Chosen on all validation: init_scale=0.0 (**differs from now**).

| | HR@10 | NDCG@10 |
|---|---|---|
| nested (honest) | 0.7433 | 0.5076 |
| current setting, same questions | 0.7430 | 0.5022 |
| nested - current [95% CI] | +0.0003 [-0.0072, 0.0077] | +0.0054 [0.0005, 0.0098] |

Check: kg_match feature code 14d2565a415c7782 matches the committed models.
Check: feature names of every version match reports/cf_kg_ltr_tuning_val.json.
Check: B4's scores give HR@10 0.7160 / NDCG@10 0.4798 (committed 0.716 / 0.4798).

Upstream settings of each outer fold (chosen on the same other 4 folds by items 1-5; the features of that fold were rebuilt with them):

- fold 0: paths 50, 200, hand-set, 5; KG match niche/kappa/label_max 1.0, 1.0, 500
- fold 1: paths 50, 500, uniform, 2; KG match niche/kappa/label_max 1.0, 1.0, 500
- fold 2: paths 50, 200, hand-set, 3; KG match niche/kappa/label_max 1.0, 1.0, 500
- fold 3: current
- fold 4: paths 50, 500, uniform, 2; KG match niche/kappa/label_max 1.0, 1.0, 500
- all validation: KG match niche/kappa/label_max 1.0, 1.0, 500

Read from: B4: reports\nested\b4_val.json; hub thresholds and paths: reports\nested\kg_only_val.json; KG match constants: reports\nested\kg_match_val.json.

| | HR@10 | NDCG@10 | HR@10 vs B4 [95% CI] | NDCG@10 vs B4 [95% CI] |
|---|---|---|---|---|
| B4 | 0.7160 | 0.4798 | — | — |
| current setting and upstream (plain 5-fold, folds of kg_match.fold_of) | 0.7430 | 0.5022 | +0.0270 [0.0179, 0.0361] | +0.0225 [0.0164, 0.0283] |
| fully nested | 0.7433 | 0.5076 | +0.0273 [0.0171, 0.0374] | +0.0279 [0.0212, 0.0345] |

Every setting with the upstream settings chosen on all validation (KG match niche/kappa/label_max 1.0, 1.0, 500), plain 5-fold out of fold (the final setting is chosen from this table; the differences are the rejected alternatives). Trees per outer fold come from early stopping:

5-fold cross-validation of every setting. The final setting is the one with the best pooled score (NDCG@10 out of fold; README 3.6). Pooled = the 5 folds' questions together; per fold = mean ± sd of the 5 fold means.

| setting | HR@10 pooled | HR@10 per fold | NDCG@10 pooled | NDCG@10 per fold | |
|---|---|---|---|---|---|
| init_scale=0.0 (trees 251, 216, 163, 244, 336) | 0.7430 | 0.7433 ± 0.0152 | 0.5101 | 0.5105 ± 0.0184 | **final** |
| current (trees 366, 114, 170, 389, 157) | 0.7462 | 0.7464 ± 0.0136 | 0.5038 | 0.5041 ± 0.0160 | current |
| lambdarank_truncation_level=50 (trees 166, 129, 189, 503, 173) | 0.7425 | 0.7427 ± 0.0134 | 0.5033 | 0.5035 ± 0.0137 |  |
| min_data_in_leaf=500 (trees 206, 139, 125, 159, 169) | 0.7422 | 0.7423 ± 0.0093 | 0.5025 | 0.5027 ± 0.0148 |  |
| num_leaves=31 (trees 132, 124, 166, 117, 51) | 0.7419 | 0.7420 ± 0.0122 | 0.5014 | 0.5015 ± 0.0140 |  |
| num_leaves=7 (trees 583, 232, 102, 527, 203) | 0.7384 | 0.7388 ± 0.0171 | 0.5011 | 0.5015 ± 0.0190 |  |
| lambdarank_truncation_level=10 (trees 220, 172, 93, 310, 177) | 0.7403 | 0.7406 ± 0.0148 | 0.5007 | 0.5011 ± 0.0158 |  |
| min_data_in_leaf=50 (trees 116, 181, 143, 210, 125) | 0.7384 | 0.7387 ± 0.0149 | 0.5003 | 0.5005 ± 0.0131 |  |
| init_scale=8.0 (trees 270, 230, 41, 325, 115) | 0.7243 | 0.7247 ± 0.0162 | 0.4890 | 0.4893 ± 0.0164 |  |
