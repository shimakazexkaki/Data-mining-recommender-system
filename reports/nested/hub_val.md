# Hub thresholds: nested choice (15 settings, KG-only with hand-set weights and 3 paths)

Nested 5-fold cross-validation on validation (README 3.6). Each question is scored by a setting chosen on the other 4 folds. Folds: kg_match.fold_of.

| outer fold | questions | setting chosen on the other 4 folds | same as now |
|---|---|---|---|
| 0 | 723 | 50, 200 | **no** |
| 1 | 736 | 50, 500 | yes |
| 2 | 787 | 50, 200 | **no** |
| 3 | 754 | 50, 500 | yes |
| 4 | 743 | 50, 500 | yes |

Current setting: 50, 500. Chosen on all validation: 50, 500 (same as now).

| | HR@10 | NDCG@10 |
|---|---|---|
| nested (honest) | 0.3401 | 0.2175 |
| current setting, same questions | 0.3460 | 0.2200 |
| nested - current [95% CI] | -0.0059 [-0.0102, -0.0019] | -0.0025 [-0.0044, -0.0008] |

Check: 15 of 15 hub settings give exactly the HR@10 / NDCG@10 of reports/kg_tuning_strict.json.

Setting = artist neighbour limit, label size limit.

5-fold cross-validation of every setting. The final setting is the one with the best pooled score (NDCG@10, ties: smaller label limit, then smaller artist limit; KG-only is not trained, so this is its score on all validation questions; README 3.6). Pooled = the 5 folds' questions together; per fold = mean ± sd of the 5 fold means.

| setting | HR@10 pooled | HR@10 per fold | NDCG@10 pooled | NDCG@10 per fold | |
|---|---|---|---|---|---|
| 50, 500 | 0.3460 | 0.3461 ± 0.0182 | 0.2200 | 0.2201 ± 0.0126 | **final**, current |
| 50, 200 | 0.3420 | 0.3421 ± 0.0251 | 0.2191 | 0.2192 ± 0.0167 |  |
| 50, 2000 | 0.3404 | 0.3405 ± 0.0233 | 0.2167 | 0.2169 ± 0.0134 |  |
| 50, 100 | 0.3374 | 0.3375 ± 0.0212 | 0.2166 | 0.2167 ± 0.0137 |  |
| 100, 200 | 0.3393 | 0.3394 ± 0.0223 | 0.2156 | 0.2157 ± 0.0147 |  |
| 100, 500 | 0.3385 | 0.3387 ± 0.0186 | 0.2154 | 0.2156 ± 0.0127 |  |
| 100, 2000 | 0.3324 | 0.3325 ± 0.0210 | 0.2124 | 0.2125 ± 0.0127 |  |
| 100, 100 | 0.3302 | 0.3303 ± 0.0200 | 0.2112 | 0.2113 ± 0.0127 |  |
| 300, 500 | 0.3326 | 0.3328 ± 0.0155 | 0.2111 | 0.2113 ± 0.0122 |  |
| 300, 200 | 0.3342 | 0.3343 ± 0.0164 | 0.2110 | 0.2111 ± 0.0129 |  |
| 300, 2000 | 0.3283 | 0.3286 ± 0.0175 | 0.2088 | 0.2089 ± 0.0123 |  |
| 50, 50 | 0.3185 | 0.3184 ± 0.0142 | 0.2073 | 0.2073 ± 0.0102 |  |
| 300, 100 | 0.3259 | 0.3260 ± 0.0184 | 0.2070 | 0.2071 ± 0.0123 |  |
| 100, 50 | 0.3139 | 0.3140 ± 0.0136 | 0.2034 | 0.2035 ± 0.0107 |  |
| 300, 50 | 0.3107 | 0.3108 ± 0.0158 | 0.1998 | 0.1999 ± 0.0106 |  |
