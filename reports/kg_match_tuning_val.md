# KG match ranker on validation

Written by `scripts/kg_match_tune.py`. Out-of-fold = every question is scored by a model that never saw its answer (5 folds over all 3,743 questions). Only validation answers are used; test is never touched.

## 1. Result

| version | HR@10 | NDCG@10 | HR@30 | HR@10 first 1,000 | HR@10 vs KG-only [95% CI] |
|---|---|---|---|---|---|
| KG-only (stored paths) | 0.3460 | 0.2200 | — | 0.3450 | — |
| **KG match, 16 features** | 0.5832 | 0.3804 | 0.8063 | 0.5780 | +0.2372 [0.2215, 0.2538] |
| no training: sum of the 9 genre, area and era features | 0.4937 | 0.3167 | 0.7248 | 0.4780 | +0.1477 [0.1301, 0.1667] |
| links only (3 features) | 0.4328 | 0.2914 | 0.5880 | 0.4260 | +0.0868 [0.0753, 0.098] |
| facts only (13 features: genre, area, era, script, type) | 0.5474 | 0.3463 | 0.7873 | 0.5340 | +0.2014 [0.1835, 0.2193] |
| without undated facts about the candidate itself (README section 7, known issue 5) | 0.5180 | 0.3404 | 0.7539 | 0.5260 | +0.1721 [0.1579, 0.1876] |
| without artist popularity (listeners weighted by plays only) | 0.5431 | 0.3503 | 0.7828 | 0.5400 | +0.1972 [0.1814, 0.2137] |
| without co-credit edges (they come from all ListenBrainz users' listens) | 0.5474 | 0.3589 | 0.7809 | 0.5410 | +0.2014 [0.1838, 0.2188] |
| control: every question gets another question's listener (chance is 0.10) | 0.1213 | 0.0558 | 0.3353 | 0.1220 | -0.2247 [-0.2431, -0.2065] |

## 2. Number of trees (chosen: 500)

Chosen by NDCG@10 on the 2,743 questions outside the first 1,000.

| trees | HR@10 other 2,743 | NDCG@10 other 2,743 | HR@10 first 1,000 | NDCG@10 first 1,000 |
|---|---|---|---|---|
| 50 | 0.5727 | 0.3713 | 0.5700 | 0.3516 |
| 100 | 0.5811 | 0.3781 | 0.5730 | 0.3601 |
| 150 | 0.5822 | 0.3807 | 0.5770 | 0.3668 |
| 200 | 0.5848 | 0.3830 | 0.5740 | 0.3704 |
| 300 | 0.5840 | 0.3833 | 0.5790 | 0.3706 |
| 400 | 0.5848 | 0.3836 | 0.5790 | 0.3705 |
| 500 | 0.5851 | 0.3840 | 0.5780 | 0.3705 |
| 600 | 0.5844 | 0.3832 | 0.5760 | 0.3700 |
| 800 | 0.5833 | 0.3832 | 0.5750 | 0.3704 |
| 1000 | 0.5840 | 0.3835 | 0.5750 | 0.3706 |

## 3. Can the chances be trusted?

Softmax over the 100 candidates with temperature 1.0412. Candidates grouped by their chance.

| chance | candidates | mean chance | share that is the answer |
|---|---|---|---|
| 0.0%–0.2% | 122,538 | 0.09% | 0.11% |
| 0.2%–0.5% | 91,707 | 0.33% | 0.29% |
| 0.5%–1.0% | 70,549 | 0.72% | 0.63% |
| 1.0%–2.0% | 55,771 | 1.38% | 1.36% |
| 2.0%–5.0% | 23,862 | 2.95% | 3.22% |
| 5.0%–10.0% | 5,782 | 6.85% | 7.54% |
| 10.0%–20.0% | 2,442 | 13.71% | 15.44% |
| 20.0%–40.0% | 1,140 | 27.53% | 26.93% |
| 40.0%–100.0% | 509 | 58.20% | 49.12% |

## 4. Share of the split gain in the final model

genre_lab 18%, area_own 14%, genre_own 13%, link_via_artist 12%, link_via_label 11%, genre_nb 5%, link_direct 5%, area_nb 5%, area_lab 5%, era_own 3%, type_own 3%, era_lab 2%, script_own 1%, era_nb 1%, script_nb 1%, script_lab 0%
