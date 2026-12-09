# Faithfulness audit (test): 50 evidence texts shown with CF+KG no undated's top ten, seed 2026

Texts with every statement confirmed from the raw inputs: 50 / 50

| statement | checked | confirmed | dated? |
|---|---|---|---|
| link: direct | 6 | 6 | yes: test-cut KG edges and 2024 plays |
| link: label | 41 | 41 | yes: test-cut KG edges and 2024 plays |
| link: via artist | 16 | 16 | yes: test-cut KG edges and 2024 plays |
| neighbourhood | 41 | 41 | no: 2026 dump attributes |
| own facts | 47 | 47 | no: 2026 dump attributes |
| ratios (xN) inside own and around | 196 | (inside the two rows above) | no |

## Negative control: altered copies of the same texts

| alteration | altered | rejected |
|---|---|---|
| link label size +1 | 41 | 41 |
| link play count +1 | 63 | 63 |
| neighbourhood first two items swapped | 40 | 40 |
| neighbourhood ratio +1 | 40 | 40 |
| own first two items swapped | 42 | 42 |
| own ratio +1 | 34 | 34 |

## Coverage: every item of the top ten (no sampling)

| method | items | with a text | link | fact >= 1.5x only | neither |
|---|---|---|---|---|---|
| CF+KG | 36,560 | 33,005 (90.3%) | 19,265 (52.7%) | 8,101 (22.2%) | 5,639 (15.4%) |
| CF+KG no undated | 36,560 | 30,173 (82.5%) | 18,099 (49.5%) | 6,481 (17.7%) | 5,593 (15.3%) |

Items without a text are outside KG match's 40 best candidates of the question.

## Problems

none
