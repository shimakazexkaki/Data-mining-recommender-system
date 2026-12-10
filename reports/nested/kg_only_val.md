# KG-only: nested choice of hub thresholds, then paths kept and relation weights

Nested 5-fold cross-validation on validation (README 3.6). Each question is scored by a setting chosen on the other 4 folds. Folds: kg_match.fold_of.

| outer fold | questions | setting chosen on the other 4 folds | same as now |
|---|---|---|---|
| 0 | 723 | 50, 200, hand-set, 5 | **no** |
| 1 | 736 | 50, 500, uniform, 2 | **no** |
| 2 | 787 | 50, 200, hand-set, 3 | **no** |
| 3 | 754 | 50, 500, hand-set, 3 | yes |
| 4 | 743 | 50, 500, uniform, 2 | **no** |

Current setting: 50, 500, hand-set, 3. Chosen on all validation: 50, 500, hand-set, 3 (same as now).

| | HR@10 | NDCG@10 |
|---|---|---|
| nested (honest) | 0.3396 | 0.2159 |
| current setting, same questions | 0.3460 | 0.2200 |
| nested - current [95% CI] | -0.0064 [-0.0118, -0.0013] | -0.0041 [-0.0067, -0.0017] |

Setting = artist limit, label limit, relation weights, paths kept per candidate.

With the hub thresholds chosen on all validation (50, 500):

5-fold cross-validation of every setting. The final setting is the one with the best pooled score (NDCG@10; KG-only is not trained, so this is its score on all validation questions; README 3.6). Pooled = the 5 folds' questions together; per fold = mean ± sd of the 5 fold means.

| setting | HR@10 pooled | HR@10 per fold | NDCG@10 pooled | NDCG@10 per fold | |
|---|---|---|---|---|---|
| 50, 500, hand-set, 3 | 0.3460 | 0.3461 ± 0.0182 | 0.2200 | 0.2201 ± 0.0126 | **final**, current |
| 50, 500, uniform, 2 | 0.3478 | 0.3480 ± 0.0197 | 0.2200 | 0.2201 ± 0.0118 |  |
| 50, 500, hand-set, 2 | 0.3444 | 0.3446 ± 0.0197 | 0.2192 | 0.2193 ± 0.0119 |  |
| 50, 500, hand-set, 5 | 0.3446 | 0.3448 ± 0.0195 | 0.2192 | 0.2193 ± 0.0123 |  |
| 50, 500, hand-set, 10 | 0.3444 | 0.3445 ± 0.0191 | 0.2183 | 0.2184 ± 0.0118 |  |
| 50, 500, hand-set, all | 0.3444 | 0.3445 ± 0.0191 | 0.2183 | 0.2184 ± 0.0116 |  |
| 50, 500, uniform, 3 | 0.3438 | 0.3440 ± 0.0219 | 0.2179 | 0.2180 ± 0.0129 |  |
| 50, 500, uniform, label paths 0.6, 2 | 0.3438 | 0.3440 ± 0.0200 | 0.2168 | 0.2169 ± 0.0117 |  |
| 50, 500, uniform, label paths 0.6, 5 | 0.3420 | 0.3422 ± 0.0189 | 0.2166 | 0.2167 ± 0.0115 |  |
| 50, 500, uniform, 1 | 0.3454 | 0.3455 ± 0.0181 | 0.2164 | 0.2165 ± 0.0122 |  |
| 50, 500, uniform, 10 | 0.3430 | 0.3432 ± 0.0208 | 0.2164 | 0.2165 ± 0.0125 |  |
| 50, 500, uniform, label paths 0.6, all | 0.3420 | 0.3421 ± 0.0192 | 0.2164 | 0.2165 ± 0.0115 |  |
| 50, 500, hand-set, 1 | 0.3452 | 0.3452 ± 0.0173 | 0.2163 | 0.2164 ± 0.0122 |  |
| 50, 500, uniform, 5 | 0.3433 | 0.3435 ± 0.0213 | 0.2163 | 0.2164 ± 0.0125 |  |
| 50, 500, uniform, label paths 0.6, 10 | 0.3420 | 0.3421 ± 0.0192 | 0.2163 | 0.2164 ± 0.0118 |  |
| 50, 500, uniform, label paths 0.6, 3 | 0.3414 | 0.3416 ± 0.0191 | 0.2162 | 0.2164 ± 0.0117 |  |
| 50, 500, uniform, all | 0.3430 | 0.3432 ± 0.0208 | 0.2161 | 0.2162 ± 0.0127 |  |
| 50, 500, uniform, label paths 0.6, 1 | 0.3441 | 0.3441 ± 0.0175 | 0.2138 | 0.2138 ± 0.0113 |  |
