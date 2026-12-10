# Why LambdaRank: the CF+KG features with three learners (validation, 5-fold)

Out-of-fold scores on the folds of kg_match.fold_of; every learner sees the same features and training questions. A plain comparison at the usual settings, not a nested choice. Differences: paired bootstrap over questions (2,000, seed 2026).

## clean_kg_match_no_undated (39 features)

| learner | HR@10 | NDCG@10 | HR@10 minus LambdaRank [95% CI] | NDCG@10 minus LambdaRank [95% CI] | HR@10 minus B4 [95% CI] |
|---|---|---|---|---|---|
| lambdarank | 0.7352 | 0.4979 | — | — | +0.0192 [0.0104, 0.0275] |
| binary | 0.7355 | 0.5058 | +0.0003 [-0.0064, 0.0067] | +0.0079 [0.0035, 0.0124] | +0.0195 [0.0115, 0.0275] |
| logistic | 0.7315 | 0.4958 | -0.0037 [-0.0107, 0.004] | -0.0021 [-0.007, 0.0031] | +0.0155 [0.0083, 0.023] |
| B4 | 0.7160 | 0.4798 | -0.0192 [-0.0275, -0.0104] | -0.0181 [-0.0242, -0.0116] | — |

Logistic regression converged in 5 of 5 folds. Binary LightGBM trees per fold (early stopping): 335, 234, 352, 294, 115.

