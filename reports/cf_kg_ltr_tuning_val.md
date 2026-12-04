# Learned CF + KG ranker on validation

Written by `scripts/cf_kg_ltr_tune.py`. LightGBM LambdaRank that starts from B4 and learns corrections; fixed hyper-parameters (see the json). Only validation answers are used; test is never touched.

## 1. 5-fold cross-validation over all 3,743 validation questions (out-of-fold)

| version | HR@10 | NDCG@10 | HR@10 vs B4 [95% CI] | NDCG@10 vs B4 [95% CI] | gained／lost vs B4 |
|---|---|---|---|---|---|
| B4 | 0.7160 | 0.4798 | — | — | — |
| clean | 0.7310 | 0.4915 | +0.0150 [0.0075, 0.0224] | +0.0118 [0.0067, 0.0167] | 131／75 |
| full | 0.7318 | 0.4946 | +0.0158 [0.0077, 0.0238] | +0.0149 [0.0099, 0.02] | 140／81 |

## 2. Trained on the 2,743 questions outside the first 1,000, scored once on the first 1,000

| version | HR@10 | NDCG@10 | HR@10 vs B4 [95% CI] | NDCG@10 vs B4 [95% CI] | gained／lost vs B4 |
|---|---|---|---|---|---|
| B4 | 0.7210 | 0.4816 | — | — | — |
| clean | 0.7390 | 0.4903 | +0.0180 [0.004, 0.033] | +0.0087 [-0.0009, 0.0192] | 36／18 |
| full | 0.7430 | 0.4941 | +0.0220 [0.008, 0.037] | +0.0126 [0.0034, 0.0223] | 38／16 |

## 3. Feature groups (5-fold cross-validation, all validation)

| version | HR@10 | NDCG@10 | HR@10 vs B4 [95% CI] | NDCG@10 vs B4 [95% CI] | gained／lost vs B4 |
|---|---|---|---|---|---|
| B4 + cf features only | 0.7155 | 0.4777 | -0.0005 [-0.0016, 0.0005] | -0.0020 [-0.0039, -0.0002] | 1／3 |
| + kg (path features, edge counts) | 0.7203 | 0.4815 | +0.0043 [-0.0021, 0.0112] | +0.0018 [-0.0031, 0.0066] | 90／74 |
| + kg + cf_over_kg | 0.7224 | 0.4861 | +0.0064 [-0.0011, 0.0144] | +0.0063 [0.001, 0.0117] | 118／94 |
| + kg + endpoints | 0.7246 | 0.4887 | +0.0085 [0.0013, 0.0158] | +0.0089 [0.0035, 0.0141] | 114／82 |
| + kg + confirm | 0.7229 | 0.4855 | +0.0069 [-0.0005, 0.015] | +0.0057 [0.0006, 0.011] | 121／95 |
| clean = + kg + cf_over_kg + endpoints + confirm | 0.7310 | 0.4915 | +0.0150 [0.0075, 0.0224] | +0.0118 [0.0067, 0.0167] | 131／75 |
| full = clean + popularity, genres, area | 0.7318 | 0.4946 | +0.0158 [0.0077, 0.0238] | +0.0149 [0.0099, 0.02] | 140／81 |

## 4. Final models (all validation: 80% to fit, 20% to decide when to stop): share of the split gain, top 12

- **clean** (101 rounds): cf rank 27%, cf / max cf in question 15%, question: top-1 / top-2 cf 11%, cf z-score in question 7%, kg score / max in question 5%, endpoints: min 2024 listeners of start 4%, cf over KG: neighbours played 4%, ln(1 + label edges) 4%, kg rank 3%, confirm: max link / max cf 3%, ln(1 + cf) 2%, best path score 2%
- **full** (104 rounds): cf rank 20%, cf / max cf in question 18%, question: top-1 / top-2 cf 10%, cf z-score in question 9%, kg score / max in question 4%, genre overlap (play-weighted, / profile) 3%, endpoints: min 2024 listeners of start 3%, ln(1 + label edges) 3%, cf over KG: neighbours played 3%, confirm: max link / max cf 3%, ln(1 + 2024 plays) 2%, best path score 2%
