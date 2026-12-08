# Post-test analyses (frozen methods; reads the answer keys)

## 0. Paired comparisons on test (2,000 resamples of questions, seed 2026, as eval_subset.py)

| comparison | HR@10 difference [95% CI] | NDCG@10 difference [95% CI] | only this hits / only the other | reports/ says |
|---|---|---|---|---|
| time-valid - B4 | +0.025 [+0.016, +0.034] | +0.021 [+0.015, +0.026] | 179 / 87 | +0.025 [0.016, 0.035], 179/87 |
| full - time-valid | +0.014 [+0.005, +0.022] | +0.012 [+0.007, +0.016] | 145 / 95 | +0.014 [0.006, 0.022], 145/95 |
| full - clean | +0.023 [+0.014, +0.032] | +0.019 [+0.013, +0.024] | 192 / 108 | +0.023 [0.014, 0.032], 192/108 |
| time-valid - clean | +0.009 [+0.003, +0.016] | +0.007 [+0.004, +0.011] | 89 / 55 | (not compared before) |

## 1. Which KG reason the answer carries (test)

path = a stored KG path (Section 4.1); link = the evidence text names a KG link to an artist the user played; fact = the text shows a genre or area at least 1.5x over-represented in the user's profile. Paths and links use the test-cut KG (dated); facts are undated. A text exists only for KG match's 40 best candidates.

| group | n | path | link | path or link (dated) | fact only | any reason | none | no text |
|---|---|---|---|---|---|---|---|---|
| time-valid hits | 2490 | 1339 (53.8%) | 1598 (64.2%) | 1623 (65.2%) | 498 (20.0%) | 2121 (85.2%) | 369 (14.8%) | 144 (5.8%) |
| time-valid gained vs B4 | 179 | 128 (71.5%) | 140 (78.2%) | 141 (78.8%) | 15 (8.4%) | 156 (87.2%) | 23 (12.8%) | 8 (4.5%) |
| time-valid lost vs B4 | 87 | 30 (34.5%) | 47 (54.0%) | 49 (56.3%) | 15 (17.2%) | 64 (73.6%) | 23 (26.4%) | 23 (26.4%) |
| full hits | 2540 | 1350 (53.1%) | 1633 (64.3%) | 1649 (64.9%) | 549 (21.6%) | 2198 (86.5%) | 342 (13.5%) | 114 (4.5%) |
| full gained vs B4 | 266 | 151 (56.8%) | 181 (68.0%) | 182 (68.4%) | 60 (22.6%) | 242 (91.0%) | 24 (9.0%) | 7 (2.6%) |
| full lost vs B4 | 124 | 42 (33.9%) | 53 (42.7%) | 64 (51.6%) | 9 (7.3%) | 73 (58.9%) | 51 (41.1%) | 52 (41.9%) |
| B4 hits | 2398 | 1241 (51.8%) | 1505 (62.8%) | 1531 (63.8%) | 498 (20.8%) | 2029 (84.6%) | 369 (15.4%) | 159 (6.6%) |
| all test answers | 3656 | 1688 (46.2%) | 1985 (54.3%) | 2090 (57.2%) | 719 (19.7%) | 2809 (76.8%) | 847 (23.2%) | 543 (14.9%) |

Share of the answers B4 ranks outside its top ten that each method puts in its top ten (95% interval):

| B4 rank | n | KG match | time-valid | full |
|---|---|---|---|---|
| 11-20 | 515 | 0.390 [0.348, 0.433] | 0.280 [0.243, 0.317] | 0.383 [0.340, 0.427] |
| 21-50 | 529 | 0.246 [0.208, 0.284] | 0.066 [0.045, 0.089] | 0.129 [0.100, 0.159] |
| 51-100 | 214 | 0.131 [0.089, 0.178] | 0.000 [0.000, 0.000] | 0.005 [0.000, 0.014] |

## 2. Test users already active before the test period (any listen in 2025H1)

| test subset | n | KG-only | KG match | B4 | time-valid | full | time-valid - B4 | full - B4 |
|---|---|---|---|---|---|---|---|---|
| all | 3,656 | 0.339 | 0.552 | 0.656 | 0.681 | 0.695 | +0.025 [+0.016, +0.034] | +0.039 [+0.029, +0.049] |
| listened in 2025H1 | 3,612 | 0.337 | 0.550 | 0.655 | 0.680 | 0.694 | +0.025 [+0.016, +0.034] | +0.039 [+0.029, +0.050] |
| no listen in 2025H1 | 44 | 0.477 | 0.659 | 0.727 | 0.750 | 0.750 | +0.023 [+0.000, +0.068] | +0.023 [+0.000, +0.068] |

## 3. Validation to test

Validation numbers of the learned rankers are cross-validated (each question scored by a model that never saw it).

| questions | n | KG-only | KG match | B4 | time-valid | full |
|---|---|---|---|---|---|---|
| val, all | 3,743 | 0.346 | 0.588 | 0.716 | 0.735 | 0.746 |
| test, all | 3,656 | 0.339 | 0.552 | 0.656 | 0.681 | 0.695 |
| val, users in both splits | 3,099 | 0.347 | 0.591 | 0.714 | 0.734 | 0.746 |
| test, same users | 3,099 | 0.330 | 0.545 | 0.658 | 0.681 | 0.691 |

val: answer listeners mean 10.98, share with 3-4 listeners 0.158

test: answer listeners mean 10.89, share with 3-4 listeners 0.155

B4 by answer popularity, val vs test:

| answer listeners | val n | val B4 | test n | test B4 |
|---|---|---|---|---|
| 3-4 | 593 | 0.681 | 566 | 0.643 |
| 5-9 | 1154 | 0.723 | 1158 | 0.671 |
| 10-22 | 1996 | 0.722 | 1932 | 0.651 |

Users in both splits by the share of their 2025H1 plays on artists they did not play before 2025 (tertile cuts 0.15, 0.28). A larger share = a taste that moved more before the test period:

| 2025H1 new-artist share | n | split | KG-only | KG match | B4 | time-valid | full |
|---|---|---|---|---|---|---|---|
| low | 1033 | val | 0.369 | 0.620 | 0.753 | 0.775 | 0.774 |
| low | 1033 | test | 0.358 | 0.568 | 0.662 | 0.693 | 0.710 |
| middle | 1033 | val | 0.349 | 0.588 | 0.685 | 0.707 | 0.723 |
| middle | 1033 | test | 0.333 | 0.537 | 0.682 | 0.692 | 0.691 |
| high | 1033 | val | 0.323 | 0.566 | 0.703 | 0.720 | 0.741 |
| high | 1033 | test | 0.298 | 0.530 | 0.630 | 0.657 | 0.673 |

Same users: share of period plays that go to artists played before 2025: 2025H1 0.822, 2025H2 0.766
