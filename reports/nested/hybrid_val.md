# CF + KG formula hybrids (experiment 10): nested 5-fold cross-validation

Each question is scored with the value chosen (or the regression fitted) on the other 4 folds of kg_match.fold_of. Differences to B4 over all 3,743 validation questions, paired bootstrap (2,000, seed 2026).

Check: B4 alone gives HR@10 0.7160 / NDCG@10 0.4798 (committed 0.716 / 0.4798).

| method | value chosen per outer fold (0-4) | chosen on all val | committed value | HR@10 | NDCG@10 | HR@10 vs B4 [95% CI] | NDCG@10 vs B4 [95% CI] |
|---|---|---|---|---|---|---|---|
| B4 alone | - | - | - | 0.7160 | 0.4798 | — | — |
| KG-only alone | - | - | - | 0.3460 | 0.2200 | -0.3700 [-0.3901, -0.3511] | -0.2598 [-0.2743, -0.2457] |
| fusion (lam) | 0.1, 0.02, 0.02, 0.02, 0.02 | 0.02 | 0.02 | 0.7149 | 0.4805 | -0.0011 [-0.0048, 0.0027] | +0.0007 [-0.0013, 0.0027] |
| rrf (w) | 0.1, 0.1, 0.1, 0.1, 0.1 | 0.1 | 0.1 | 0.7168 | 0.4808 | +0.0008 [-0.0029, 0.0043] | +0.0011 [-0.0006, 0.0027] |
| slots (slots) | 0, 0, 0, 0, 0 | 0 | 0 | 0.7160 | 0.4798 | +0.0000 [0.0, 0.0] | +0.0000 [0.0, 0.0] |
| logistic regression | fitted on the other 4 folds | - | - | 0.7149 | 0.4817 | -0.0011 [-0.0069, 0.0048] | +0.0020 [-0.0016, 0.0054] |

## fusion (lam)

5-fold cross-validation of every setting. The final setting is the one with the best pooled score (HR@10, then NDCG@10; the formula is not trained, so this is its score on all validation questions; README 3.6). Pooled = the 5 folds' questions together; per fold = mean ± sd of the 5 fold means.

| setting | HR@10 pooled | HR@10 per fold | NDCG@10 pooled | NDCG@10 per fold | |
|---|---|---|---|---|---|
| 0.02 | 0.7179 | 0.7183 ± 0.0182 | 0.4808 | 0.4811 ± 0.0195 | **final**, current |
| 0.05 | 0.7163 | 0.7166 ± 0.0174 | 0.4817 | 0.4821 ± 0.0200 |  |
| 0 | 0.7160 | 0.7163 ± 0.0146 | 0.4798 | 0.4801 ± 0.0190 |  |
| 0.1 | 0.7152 | 0.7155 ± 0.0160 | 0.4810 | 0.4814 ± 0.0199 |  |
| 0.2 | 0.7042 | 0.7044 ± 0.0131 | 0.4715 | 0.4719 ± 0.0194 |  |
| 0.3 | 0.6957 | 0.6959 ± 0.0090 | 0.4597 | 0.4601 ± 0.0192 |  |
| 0.5 | 0.6733 | 0.6733 ± 0.0087 | 0.4302 | 0.4303 ± 0.0107 |  |
| 1.0 | 0.6089 | 0.6090 ± 0.0149 | 0.3815 | 0.3816 ± 0.0130 |  |

## rrf (w)

5-fold cross-validation of every setting. The final setting is the one with the best pooled score (HR@10, then NDCG@10; the formula is not trained, so this is its score on all validation questions; README 3.6). Pooled = the 5 folds' questions together; per fold = mean ± sd of the 5 fold means.

| setting | HR@10 pooled | HR@10 per fold | NDCG@10 pooled | NDCG@10 per fold | |
|---|---|---|---|---|---|
| 0.1 | 0.7168 | 0.7171 ± 0.0160 | 0.4808 | 0.4811 ± 0.0195 | **final**, current |
| 0 | 0.7160 | 0.7163 ± 0.0146 | 0.4798 | 0.4801 ± 0.0190 |  |
| 0.3 | 0.7139 | 0.7142 ± 0.0153 | 0.4709 | 0.4712 ± 0.0182 |  |
| 0.2 | 0.7133 | 0.7137 ± 0.0171 | 0.4764 | 0.4767 ± 0.0180 |  |
| 0.5 | 0.7053 | 0.7056 ± 0.0130 | 0.4535 | 0.4538 ± 0.0180 |  |
| 1.0 | 0.6583 | 0.6585 ± 0.0103 | 0.3950 | 0.3953 ± 0.0148 |  |

## slots (slots)

5-fold cross-validation of every setting. The final setting is the one with the best pooled score (HR@10, then NDCG@10; the formula is not trained, so this is its score on all validation questions; README 3.6). Pooled = the 5 folds' questions together; per fold = mean ± sd of the 5 fold means.

| setting | HR@10 pooled | HR@10 per fold | NDCG@10 pooled | NDCG@10 per fold | |
|---|---|---|---|---|---|
| 0 | 0.7160 | 0.7163 ± 0.0146 | 0.4798 | 0.4801 ± 0.0190 | **final**, current |
| 1 | 0.7104 | 0.7105 ± 0.0141 | 0.4781 | 0.4784 ± 0.0188 |  |
| 2 | 0.7021 | 0.7022 ± 0.0145 | 0.4757 | 0.4760 ± 0.0188 |  |
| 3 | 0.6861 | 0.6862 ± 0.0137 | 0.4708 | 0.4710 ± 0.0185 |  |
