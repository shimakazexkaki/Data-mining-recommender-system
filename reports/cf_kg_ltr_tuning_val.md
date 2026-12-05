# Learned CF + KG ranker on validation

Written by `scripts/cf_kg_ltr_tune.py`. LightGBM LambdaRank that starts from B4 and learns corrections; fixed hyper-parameters (see the json). Only validation answers are used; test is never touched.

## 1. 5-fold cross-validation over all 3,743 validation questions (out-of-fold)

| version | HR@10 | NDCG@10 | HR@10 vs B4 [95% CI] | NDCG@10 vs B4 [95% CI] | gained／lost vs B4 |
|---|---|---|---|---|---|
| B4 | 0.7160 | 0.4798 | — | — | — |
| clean | 0.7283 | 0.4912 | +0.0123 [0.0051, 0.02] | +0.0115 [0.0063, 0.0165] | 131／85 |
| full | 0.7320 | 0.4953 | +0.0160 [0.008, 0.024] | +0.0155 [0.0105, 0.0207] | 141／81 |
| clean_kg_match | 0.7457 | 0.5033 | +0.0297 [0.0198, 0.039] | +0.0235 [0.017, 0.0299] | 244／133 |
| clean_kg_match_no_undated | 0.7347 | 0.4969 | +0.0187 [0.0099, 0.0275] | +0.0171 [0.0107, 0.023] | 182／112 |

## 2. Trained on the 2,743 questions outside the first 1,000, scored once on the first 1,000

| version | HR@10 | NDCG@10 | HR@10 vs B4 [95% CI] | NDCG@10 vs B4 [95% CI] | gained／lost vs B4 |
|---|---|---|---|---|---|
| B4 | 0.7210 | 0.4816 | — | — | — |
| clean | 0.7330 | 0.4900 | +0.0120 [0.001, 0.023] | +0.0084 [0.0011, 0.0158] | 22／10 |
| full | 0.7430 | 0.4941 | +0.0220 [0.008, 0.037] | +0.0126 [0.0034, 0.0223] | 38／16 |
| clean_kg_match | 0.7550 | 0.4994 | +0.0340 [0.013, 0.054] | +0.0178 [0.0047, 0.0309] | 71／37 |
| clean_kg_match_no_undated | 0.7480 | 0.4989 | +0.0270 [0.009, 0.045] | +0.0173 [0.0056, 0.0291] | 54／27 |

## 3. Feature groups (5-fold cross-validation, all validation)

| version | HR@10 | NDCG@10 | HR@10 vs B4 [95% CI] | NDCG@10 vs B4 [95% CI] | gained／lost vs B4 |
|---|---|---|---|---|---|
| B4 + cf features only | 0.7155 | 0.4777 | -0.0005 [-0.0016, 0.0005] | -0.0020 [-0.0039, -0.0002] | 1／3 |
| + kg (path features, edge counts) | 0.7203 | 0.4818 | +0.0043 [-0.0021, 0.011] | +0.0020 [-0.0027, 0.0067] | 88／72 |
| + kg + cf_over_kg | 0.7192 | 0.4849 | +0.0032 [-0.0043, 0.011] | +0.0052 [-0.0, 0.0105] | 113／101 |
| + kg + endpoints | 0.7246 | 0.4887 | +0.0085 [0.0013, 0.0158] | +0.0089 [0.0035, 0.0141] | 114／82 |
| + kg + confirm | 0.7232 | 0.4861 | +0.0072 [0.0, 0.015] | +0.0064 [0.0014, 0.0115] | 114／87 |
| clean = + kg + cf_over_kg + endpoints + confirm | 0.7283 | 0.4912 | +0.0123 [0.0051, 0.02] | +0.0115 [0.0063, 0.0165] | 131／85 |
| full = clean + popularity, genres, area | 0.7320 | 0.4953 | +0.0160 [0.008, 0.024] | +0.0155 [0.0105, 0.0207] | 141／81 |
| + kg_match only (no kg, cf_over_kg, endpoints, confirm) | 0.7406 | 0.4968 | +0.0246 [0.0152, 0.0334] | +0.0171 [0.0111, 0.0229] | 192／100 |
| clean_kg_match = clean + kg_match | 0.7457 | 0.5033 | +0.0297 [0.0198, 0.039] | +0.0235 [0.017, 0.0299] | 244／133 |
| clean_kg_match without the candidate's own genres, area, era, type | 0.7419 | 0.5013 | +0.0259 [0.0163, 0.035] | +0.0215 [0.0152, 0.0277] | 211／114 |
| clean_kg_match without any genres, area, era, type (also of KG neighbours and label mates) | 0.7347 | 0.4969 | +0.0187 [0.0099, 0.0275] | +0.0171 [0.0107, 0.023] | 182／112 |

## 4. Final models (all validation: 80% to fit, 20% to decide when to stop): share of the split gain, top 12

- **clean** (101 rounds): cf rank 25%, cf / max cf in question 16%, question: top-1 / top-2 cf 11%, cf z-score in question 7%, kg score / max in question 5%, endpoints: min 2024 listeners of start 4%, cf over KG: neighbours played 4%, ln(1 + label edges) 4%, kg rank 3%, confirm: max link / max cf 3%, ln(1 + cf) 2%, best path score 2%
- **full** (104 rounds): cf rank 21%, cf / max cf in question 18%, question: top-1 / top-2 cf 10%, cf z-score in question 9%, kg score / max in question 4%, genre overlap (play-weighted, / profile) 4%, endpoints: min 2024 listeners of start 3%, ln(1 + label edges) 3%, cf over KG: neighbours played 3%, confirm: max link / max cf 3%, ln(1 + 2024 plays) 2%, best path score 2%
- **clean_kg_match** (262 rounds): cf rank 13%, cf / max cf in question 13%, cf z-score in question 8%, question: top-1 / top-2 cf 6%, kg match: genre_own 4%, kg match: area_own 4%, kg match: area_lab 4%, kg match: link_via_artist 3%, kg match: link_via_label 3%, kg match: genre_lab 2%, cf over KG: neighbours played 2%, kg score / max in question 2%
- **clean_kg_match_no_undated** (154 rounds): cf rank 18%, cf / max cf in question 17%, question: top-1 / top-2 cf 9%, cf z-score in question 8%, kg match: link_via_label 5%, kg match: link_via_artist 5%, kg match: script_lab 4%, cf over KG: neighbours played 4%, ln(1 + label edges) 3%, endpoints: min 2024 listeners of start 2%, kg score / max in question 2%, confirm: max link / max cf 2%
