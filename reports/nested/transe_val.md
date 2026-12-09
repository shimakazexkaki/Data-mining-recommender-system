# TransE (relations only): nested 5-fold cross-validation

Nested 5-fold cross-validation on validation (README 3.6). Each question is scored by a setting chosen on the other 4 folds. Folds: kg_match.fold_of.

| outer fold | questions | setting chosen on the other 4 folds | same as now |
|---|---|---|---|
| 0 | 723 | 128, 2.0, 100, knn10 | **no** |
| 1 | 736 | 128, 2.0, 100, knn10 | **no** |
| 2 | 787 | 128, 2.0, 100, knn10 | **no** |
| 3 | 754 | 64, 2.0, 100, knn10 | **no** |
| 4 | 743 | 128, 2.0, 100, knn10 | **no** |

Current setting: 128, 1.0, 100, centroid. Chosen on all validation: 128, 2.0, 100, knn10 (**differs from now**).

| | HR@10 | NDCG@10 |
|---|---|---|
| nested (honest) | 0.2688 | 0.1538 |
| current setting, same questions | 0.1531 | 0.0807 |
| nested - current [95% CI] | +0.1157 [0.1042, 0.1272] | +0.0731 [0.0659, 0.0805] |

A setting is (dim, margin, epoch, scoring). There is no committed TransE setting, so "current" is the default registered before the run: dim 128, margin 1, epoch 100, centroid. Selection: HR@10, then NDCG@10.

## Every setting

Each dimension, margin and scoring at its best epoch (all 120 settings are in the json).

5-fold cross-validation of every setting. The final setting is the one with the best pooled score (HR@10, then NDCG@10; README 3.6). Pooled = the 5 folds' questions together; per fold = mean ± sd of the 5 fold means.

| setting | HR@10 pooled | HR@10 per fold | NDCG@10 pooled | NDCG@10 per fold | |
|---|---|---|---|---|---|
| dim 64, margin 1, epoch 100, centroid | 0.1627 | 0.1625 ± 0.0101 | 0.0851 | 0.0851 ± 0.0063 |  |
| dim 64, margin 1, epoch 100, knn10 | 0.2100 | 0.2099 ± 0.0113 | 0.1136 | 0.1136 ± 0.0081 |  |
| dim 64, margin 1, epoch 100, wmean | 0.1910 | 0.1909 ± 0.0096 | 0.1050 | 0.1050 ± 0.0081 |  |
| dim 64, margin 2, epoch 100, centroid | 0.2004 | 0.2002 ± 0.0203 | 0.1087 | 0.1087 ± 0.0122 |  |
| dim 64, margin 2, epoch 100, knn10 | 0.2693 | 0.2694 ± 0.0188 | 0.1501 | 0.1502 ± 0.0110 |  |
| dim 64, margin 2, epoch 100, wmean | 0.2351 | 0.2350 ± 0.0168 | 0.1332 | 0.1332 ± 0.0114 |  |
| dim 128, margin 1, epoch 100, centroid | 0.1531 | 0.1530 ± 0.0097 | 0.0807 | 0.0807 ± 0.0047 | current |
| dim 128, margin 1, epoch 100, knn10 | 0.2161 | 0.2160 ± 0.0159 | 0.1197 | 0.1198 ± 0.0096 |  |
| dim 128, margin 1, epoch 100, wmean | 0.1956 | 0.1955 ± 0.0134 | 0.1074 | 0.1075 ± 0.0072 |  |
| dim 128, margin 2, epoch 100, centroid | 0.1916 | 0.1915 ± 0.0192 | 0.1042 | 0.1043 ± 0.0102 |  |
| dim 128, margin 2, epoch 100, knn10 | 0.2714 | 0.2715 ± 0.0153 | 0.1537 | 0.1538 ± 0.0098 | **final** |
| dim 128, margin 2, epoch 100, wmean | 0.2330 | 0.2329 ± 0.0157 | 0.1340 | 0.1340 ± 0.0092 |  |

Epochs of the final dimension, margin and scoring (all validation):

| epoch | HR@10 | NDCG@10 |
|---|---|---|
| 10 | 0.1138 | 0.0528 |
| 20 | 0.1440 | 0.0713 |
| 30 | 0.1715 | 0.0885 |
| 40 | 0.1974 | 0.1039 |
| 50 | 0.2105 | 0.1156 |
| 60 | 0.2287 | 0.1266 |
| 70 | 0.2378 | 0.1341 |
| 80 | 0.2511 | 0.1412 |
| 90 | 0.2626 | 0.1487 |
| 100 | 0.2714 | 0.1537 |

## Against other methods

Their committed validation predictions: KG-only and B4 use settings chosen on all validation (their nested results are in kg_only_val.md and b4_val.md), KG match is out-of-fold. The first 1,000 questions are the subset of the LLM runs (rank_data.select_questions).

| method | HR@10 | NDCG@10 | HR@10, first 1,000 | NDCG@10, first 1,000 |
|---|---|---|---|---|
| TransE, nested | 0.2688 | 0.1538 | 0.2670 | 0.1586 |
| KG-only | 0.3460 | 0.2200 | 0.3450 | 0.2279 |
| KG match | 0.5880 | 0.3813 | 0.5890 | 0.3779 |
| B4 | 0.7160 | 0.4798 | 0.7210 | 0.4816 |

| TransE (nested) minus | HR@10 [95% CI] | NDCG@10 [95% CI] |
|---|---|---|
| KG-only | -0.0772 [-0.0908, -0.0633] | -0.0662 [-0.0752, -0.0572] |
| KG match | -0.3193 [-0.3356, -0.303] | -0.2275 [-0.2386, -0.2157] |
| B4 | -0.4472 [-0.4651, -0.4293] | -0.3260 [-0.339, -0.3125] |

## Coverage

- KG of the run: 1,402,284 entities (1,169,562 artists, 232,722 labels), 35 relations, 2,952,160 triples; 480 s of training on NVIDIA GeForce RTX 4090.
- Liked artists with a vector: 96.5%. Users with none: 3 questions (every candidate gets -inf, so md5 order).
- Candidates without a vector (no kept edge, ranked last): answers 13.2%, wrong options 10.4%. Strict filtering removes answers' edges more often (README section 7, known issue 8), so this works against TransE.
