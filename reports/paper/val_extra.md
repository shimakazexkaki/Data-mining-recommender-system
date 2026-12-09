# Validation analyses for the report revision (3,743 questions; learned rankers cross-validated)

## 1. Which KG reason the answer carries

path = a stored KG path; link = the evidence text names a KG link to an artist the user played; fact = the text shows a genre or area >= 1.5x over-represented in the user's profile. Paths and links use the validation-cut KG (dated); facts are undated. Texts exist for KG match's 40 best candidates (out of fold).

| group | n | path | link | path or link (dated) | fact only | any reason | none | no text |
|---|---|---|---|---|---|---|---|---|
| CF+KG hits | 2791 | 1439 (51.6%) | 1754 (62.8%) | 1770 (63.4%) | 595 (21.3%) | 2365 (84.7%) | 426 (15.3%) | 104 (3.7%) |
| gained vs B4 | 244 | 137 (56.1%) | 156 (63.9%) | 160 (65.6%) | 66 (27.0%) | 226 (92.6%) | 18 (7.4%) | 7 (2.9%) |
| lost vs B4 | 133 | 46 (34.6%) | 58 (43.6%) | 64 (48.1%) | 17 (12.8%) | 81 (60.9%) | 52 (39.1%) | 51 (38.3%) |
| no-undated hits | 2750 | 1435 (52.2%) | 1734 (63.1%) | 1753 (63.7%) | 541 (19.7%) | 2294 (83.4%) | 456 (16.6%) | 131 (4.8%) |
| no-undated gained vs B4 | 182 | 129 (70.9%) | 134 (73.6%) | 139 (76.4%) | 20 (11.0%) | 159 (87.4%) | 23 (12.6%) | 9 (4.9%) |
| no-undated lost vs B4 | 112 | 42 (37.5%) | 56 (50.0%) | 60 (53.6%) | 25 (22.3%) | 85 (75.9%) | 27 (24.1%) | 26 (23.2%) |
| B4 hits | 2680 | 1348 (50.3%) | 1656 (61.8%) | 1674 (62.5%) | 546 (20.4%) | 2220 (82.8%) | 460 (17.2%) | 148 (5.5%) |
| all answers | 3743 | 1717 (45.9%) | 2060 (55.0%) | 2141 (57.2%) | 742 (19.8%) | 2883 (77.0%) | 860 (23.0%) | 461 (12.3%) |

## 2. The >= 5-play positive: answers by their 2025H1 plays

| answer plays in 2025H1 | n | KG-only | KG match | B4 | CF+KG | no undated | CF+KG - B4 | no undated - B4 |
|---|---|---|---|---|---|---|---|---|
| 5-9 | 1,967 | 0.346 | 0.577 | 0.719 | 0.745 | 0.736 | +0.026 [+0.012, +0.040] | +0.016 [+0.005, +0.028] |
| 10-19 | 994 | 0.336 | 0.587 | 0.680 | 0.719 | 0.708 | +0.039 [+0.018, +0.061] | +0.028 [+0.008, +0.049] |
| >= 20 | 782 | 0.359 | 0.618 | 0.753 | 0.780 | 0.766 | +0.027 [+0.008, +0.045] | +0.013 [-0.004, +0.029] |
| >= 10 (a stricter positive) | 1,776 | 0.346 | 0.600 | 0.712 | 0.746 | 0.734 | +0.034 [+0.018, +0.049] | +0.021 [+0.008, +0.035] |

Answer plays in 2025H1: median 9, quartiles 6 / 17
New cold artists first played in 2025H1 by these users, by plays in 2025H1: 1: 129,838 (57.5%), 2-4: 62,958 (27.9%), 5-9: 16,242 (7.2%), >= 10: 16,745 (7.4%)

## 3. B4 settings chosen without the first 1,000 questions

62 settings. Chosen on all 3,743: ('itemknn', 'binary', 1.5, 2.0, None) (all 0.7160, first 1,000 0.7210).
Chosen on the other 2,743: ('itemknn', 'binary', 1.5, 2.0, None) (first 1,000: 0.7210).
Best possible on the first 1,000: ('itemknn', 'binary', 1.5, 2.0, None) (0.7210).
All 62 settings on all questions: median 0.6318, second best 0.7144, best 0.7160.
Top 5 on the other 2,743: ('itemknn', 'binary', 1.5, 2.0, None) rest 0.7142 dev 0.7210; ('itemknn', 'binary', 2.0, 2.0, None) rest 0.7138 dev 0.7160; ('itemknn', 'binary', 1.5, 1.5, None) rest 0.7124 dev 0.7160; ('itemknn', 'binary', 2.0, 1.5, None) rest 0.7083 dev 0.7090; ('itemknn', 'log', 1.5, 1.5, None) rest 0.7054 dev 0.7190

## 4. Negative buckets (exact 2024 listeners x plays quartile among cold artists; quartiles approximated with ntile)

80 buckets; artists per bucket: min 294, median 745, max 6179; buckets with < 1,000 artists: 52; < 500: 28; < 200: 0
Smallest buckets: 22 listeners q4: 294, 22 listeners q1: 295, 22 listeners q2: 295, 22 listeners q3: 295, 21 listeners q1: 323, 21 listeners q2: 323
