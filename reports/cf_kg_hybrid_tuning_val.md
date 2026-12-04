# CF + KG hybrids on validation

Settings chosen on the 2,743 validation questions outside the first 1,000; checked on the first 1,000 (the subset every LLM version was run on). Written by `scripts/cf_kg_hybrid_tune.py`.

## Chosen settings on the first 1,000

| method | HR@10 | NDCG@10 | HR@10 vs B4 [95% CI] | NDCG@10 vs B4 [95% CI] | HR@10 on the other 2,743 |
|---|---|---|---|---|---|
| B4 alone | 0.721 | 0.4816 | — | — | 0.7142 |
| KG-only alone | 0.345 | 0.2279 | -0.3760 [-0.414, -0.339] | -0.2537 [-0.2819, -0.2257] | 0.3463 |
| fusion (lam=0.02) | 0.724 | 0.4823 | +0.0030 [-0.003, 0.01] | +0.0008 [-0.0027, 0.0041] | 0.7156 |
| rrf (w=0.1, k=10) | 0.719 | 0.4827 | -0.0020 [-0.009, 0.006] | +0.0011 [-0.0025, 0.0049] | 0.716 |
| slots (KG slots=0) | 0.721 | 0.4816 | +0.0000 [0.0, 0.0] | +0.0000 [0.0, 0.0] | 0.7142 |
| logistic regression | 0.723 | 0.485 | +0.0020 [-0.008, 0.013] | +0.0034 [-0.0033, 0.0103] | 0.7153 |

## HR@10 by the answer's number of 2024 listeners (first 1,000)

| listeners | questions | B4 alone | KG-only alone | fusion (lam=0.02) | rrf (w=0.1, k=10) | slots (KG slots=0) | logistic regression |
|---|---|---|---|---|---|---|---|
| 3-5 | 223 | 0.722 | 0.3363 | 0.7265 | 0.722 | 0.722 | 0.7175 |
| 6-9 | 251 | 0.749 | 0.3904 | 0.757 | 0.749 | 0.749 | 0.761 |
| 10-14 | 217 | 0.7327 | 0.318 | 0.7281 | 0.7281 | 0.7327 | 0.7373 |
| 15-22 | 309 | 0.6893 | 0.3333 | 0.6926 | 0.6861 | 0.6893 | 0.6861 |

## Can the KG explain B4's picks?

| questions | B4 top-10 with a KG path | B4 hits whose answer has a KG path |
|---|---|---|
| first_1000 (1000) | 36.6% | 50.8% of 721 |
| all_val (3743) | 36.8% | 50.3% of 2680 |

## Logistic regression weights (features are not standardised)

| feature | weight |
|---|---|
| cf / max cf in question | +5.7854 |
| ln(1 + cf) | +1.1443 |
| shown paths: 1 step: band membership | +0.1033 |
| shown paths: 1 step: co-credit or collaboration | -0.2276 |
| shown paths: 1 step: family or partner (too rare to measure) | -0.4927 |
| shown paths: 2 steps: both band memberships | +0.4763 |
| shown paths: 2 steps: both co-credits | -0.0876 |
| shown paths: 2 steps: other links through an artist | -0.0349 |
| shown paths: label: released on the same label | -0.1569 |
| shown paths: label: contract or ownership (signed by, founded, ...) | +0.1337 |
| kg score (sum of shown paths) | -0.0020 |
| best path score | +0.1428 |
| ln(1 + all paths found) | +0.0789 |
| has a path | +0.2052 |
| intercept | -7.3104 |

## Every setting tried (other 2,743)

| method | setting | HR@10 | NDCG@10 |
|---|---|---|---|
| fusion | lam=0 | 0.7142 | 0.4791 |
| fusion | lam=0.02 | 0.7156 | 0.4802 |
| fusion | lam=0.05 | 0.7135 | 0.481 |
| fusion | lam=0.1 | 0.712 | 0.4795 |
| fusion | lam=0.2 | 0.6989 | 0.4695 |
| fusion | lam=0.3 | 0.6919 | 0.4585 |
| fusion | lam=0.5 | 0.6668 | 0.4275 |
| fusion | lam=1.0 | 0.6026 | 0.3787 |
| rrf | w=0 | 0.7142 | 0.4791 |
| rrf | w=0.1 | 0.716 | 0.4802 |
| rrf | w=0.2 | 0.712 | 0.4755 |
| rrf | w=0.3 | 0.7135 | 0.4701 |
| rrf | w=0.5 | 0.7029 | 0.4518 |
| rrf | w=1.0 | 0.6515 | 0.392 |
| slots | slots=0 | 0.7142 | 0.4791 |
| slots | slots=1 | 0.7094 | 0.4777 |
| slots | slots=2 | 0.7007 | 0.4752 |
| slots | slots=3 | 0.6825 | 0.4695 |
