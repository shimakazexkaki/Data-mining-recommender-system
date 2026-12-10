# KG match (16 features): nested choice of the setting and the number of trees

Nested 5-fold cross-validation on validation (README 3.6). Each question is scored by a setting chosen on the other 4 folds. Folds: kg_match.fold_of.

| outer fold | questions | setting chosen on the other 4 folds | same as now |
|---|---|---|---|
| 0 | 723 | niche=1.0, 400 | **no** |
| 1 | 736 | niche=1.0, 400 | **no** |
| 2 | 787 | niche=1.0, 500 | **no** |
| 3 | 754 | num_leaves=31, 500 | **no** |
| 4 | 743 | niche=1.0, 500 | **no** |

Current setting: current, 500. Chosen on all validation: niche=1.0, 500 (**differs from now**).

| | HR@10 | NDCG@10 |
|---|---|---|
| nested (honest) | 0.5886 | 0.3851 |
| current setting, same questions | 0.5880 | 0.3813 |
| nested - current [95% CI] | +0.0005 [-0.0069, 0.0077] | +0.0038 [-0.0003, 0.0081] |

Check: the current features, scored with the committed fold models, give the committed top ten of kg_match_val.jsonl for 3743 of 3743 questions.
A setting here is the setting plus its number of trees: 'same as now' needs both to match.

Current = current settings, committed 500 trees: HR@10 0.5880 / NDCG@10 0.3813 (committed out-of-fold on Windows: 0.588 / 0.3813).

Features: link_direct, link_via_artist, link_via_label, genre_own, genre_nb, genre_lab, area_own, area_nb, area_lab, era_own, era_nb, era_lab, script_own, script_nb, script_lab, type_own.

Every setting with its best number of trees, plain 5-fold out of fold (the final setting is chosen from this table; the differences are the rejected alternatives):

5-fold cross-validation of every setting. The final setting is the one with the best pooled score (NDCG@10 out of fold, ties: fewer trees; the number of trees is chosen the same way; README 3.6). Pooled = the 5 folds' questions together; per fold = mean ± sd of the 5 fold means.

| setting | HR@10 pooled | HR@10 per fold | NDCG@10 pooled | NDCG@10 per fold | |
|---|---|---|---|---|---|
| niche=1.0, 500 trees | 0.5886 | 0.5888 ± 0.0131 | 0.3866 | 0.3867 ± 0.0063 | **final** |
| kappa=0.5, 300 trees | 0.5851 | 0.5853 ± 0.0132 | 0.3821 | 0.3823 ± 0.0104 |  |
| label_max=2000, 600 trees | 0.5862 | 0.5865 ± 0.0174 | 0.3817 | 0.3819 ± 0.0109 |  |
| num_leaves=31, 500 trees | 0.5859 | 0.5862 ± 0.0154 | 0.3816 | 0.3818 ± 0.0107 |  |
| current, 500 trees | 0.5880 | 0.5883 ± 0.0166 | 0.3813 | 0.3814 ± 0.0104 | current |
| min_data_in_leaf=50, 600 trees | 0.5854 | 0.5857 ± 0.0156 | 0.3810 | 0.3812 ± 0.0111 |  |
| label_max=200, 500 trees | 0.5808 | 0.5811 ± 0.0177 | 0.3809 | 0.3811 ± 0.0096 |  |
| lambdarank_truncation_level=50, 800 trees | 0.5870 | 0.5872 ± 0.0162 | 0.3809 | 0.3811 ± 0.0116 |  |
| lambdarank_truncation_level=10, 800 trees | 0.5840 | 0.5843 ± 0.0154 | 0.3808 | 0.3809 ± 0.0107 |  |
| num_leaves=7, 800 trees | 0.5835 | 0.5837 ± 0.0170 | 0.3802 | 0.3803 ± 0.0104 |  |
| kappa=2.0, 800 trees | 0.5795 | 0.5797 ± 0.0119 | 0.3801 | 0.3803 ± 0.0104 |  |
| min_data_in_leaf=500, 600 trees | 0.5838 | 0.5841 ± 0.0165 | 0.3801 | 0.3802 ± 0.0110 |  |
| niche=0.25, 800 trees | 0.5696 | 0.5698 ± 0.0124 | 0.3717 | 0.3718 ± 0.0108 |  |
| niche=0.0, 500 trees | 0.5482 | 0.5483 ± 0.0068 | 0.3508 | 0.3509 ± 0.0083 |  |
