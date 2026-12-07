# KG match ranker on validation

Written by `scripts/kg_match_tune.py`. Out-of-fold = every question is scored by a model that never saw its answer (5 folds over all 3,743 questions). Only validation answers are used; test is never touched.

## 1. Result

| version | HR@10 | NDCG@10 | HR@30 | HR@10 first 1,000 | HR@10 vs KG-only [95% CI] |
|---|---|---|---|---|---|
| KG-only (stored paths) | 0.3460 | 0.2200 | — | 0.3450 | — |
| **KG match, 16 features** | 0.5880 | 0.3813 | 0.8162 | 0.5890 | +0.2421 [0.226, 0.2583] |
| no training: sum of the 9 genre, area and era features | 0.5236 | 0.3334 | 0.7694 | 0.5030 | +0.1777 [0.16, 0.1956] |
| links only (3 features) | 0.4328 | 0.2914 | 0.5880 | 0.4260 | +0.0868 [0.0753, 0.098] |
| facts only (13 features: genre, area, era, script, type) | 0.5546 | 0.3528 | 0.7986 | 0.5400 | +0.2087 [0.191, 0.2263] |
| without undated facts about the candidate itself (README section 7, known issue 5) | 0.5244 | 0.3440 | 0.7670 | 0.5350 | +0.1785 [0.1635, 0.1934] |
| without artist popularity (listeners weighted by plays only) | 0.5482 | 0.3508 | 0.7871 | 0.5310 | +0.2022 [0.1859, 0.2188] |
| without co-credit edges (they come from all ListenBrainz users' listens) | 0.5589 | 0.3643 | 0.7945 | 0.5450 | +0.2129 [0.1953, 0.2306] |
| control: every question gets another question's listener (chance is 0.10) | 0.1159 | 0.0522 | 0.3310 | 0.1230 | -0.2300 [-0.2477, -0.2121] |

## 2. Number of trees (chosen: 500)

Chosen by NDCG@10 on the 2,743 questions outside the first 1,000.

| trees | HR@10 other 2,743 | NDCG@10 other 2,743 | HR@10 first 1,000 | NDCG@10 first 1,000 |
|---|---|---|---|---|
| 50 | 0.5822 | 0.3758 | 0.5710 | 0.3616 |
| 100 | 0.5833 | 0.3783 | 0.5770 | 0.3673 |
| 150 | 0.5844 | 0.3801 | 0.5820 | 0.3708 |
| 200 | 0.5840 | 0.3796 | 0.5860 | 0.3743 |
| 300 | 0.5866 | 0.3809 | 0.5860 | 0.3769 |
| 400 | 0.5873 | 0.3819 | 0.5880 | 0.3778 |
| 500 | 0.5877 | 0.3825 | 0.5890 | 0.3779 |
| 600 | 0.5873 | 0.3824 | 0.5860 | 0.3771 |
| 800 | 0.5869 | 0.3819 | 0.5820 | 0.3754 |
| 1000 | 0.5866 | 0.3818 | 0.5830 | 0.3752 |

## 3. Can the chances be trusted?

Softmax over the 100 candidates with temperature 1.0412. Candidates grouped by their chance.

| chance | candidates | mean chance | share that is the answer |
|---|---|---|---|
| 0.0%–0.2% | 127,632 | 0.08% | 0.10% |
| 0.2%–0.5% | 87,237 | 0.33% | 0.28% |
| 0.5%–1.0% | 69,138 | 0.72% | 0.65% |
| 1.0%–2.0% | 56,344 | 1.39% | 1.38% |
| 2.0%–5.0% | 23,872 | 2.96% | 3.11% |
| 5.0%–10.0% | 5,859 | 6.88% | 7.87% |
| 10.0%–20.0% | 2,600 | 13.85% | 14.35% |
| 20.0%–40.0% | 1,118 | 27.49% | 28.26% |
| 40.0%–100.0% | 500 | 57.88% | 48.60% |

## 4. Share of the split gain in the final model

genre_lab 16%, area_own 16%, genre_own 14%, link_via_artist 11%, link_via_label 10%, area_lab 8%, link_direct 5%, genre_nb 5%, area_nb 5%, era_own 3%, type_own 2%, era_lab 2%, script_own 1%, era_nb 1%, script_nb 1%, script_lab 0%
