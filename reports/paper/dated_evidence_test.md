# Evidence with time stamps only: time-valid CF+KG (cf_kg_ltr_clean_kg_match_no_undated), test

Every item of the top ten gets the links text of kg_match.links_text: edges of the candidate in the test-cut KG (ok_strict) to artists the user played in 2024, with the play counts. No own facts and no neighbourhood (genres, area, era, type have no time stamps).

Check: 30173 of 30173 items that KG match also explained have the same links text.

## Coverage

| | items of the top ten | with a text that has a reason |
|---|---|---|
| now: links only, every item | 36,560 | 20,327 of 36,560 (55.6%) |
| before: KG match's texts (links, or own / neighbourhood facts >= 1.5x), its 40 best only | 36,560 | 24,580 of 36,560 (67.2%) |
| before, links only | 36,560 | 18,099 of 36,560 (49.5%) |

Hits (the answer in the top ten): 2,490. With a links text now: 1,648 of 2,490 (66.2%); with any reason before (facts included): 2,096 of 2,490 (84.2%).

## Faithfulness audit: 50 texts (random.Random(2026)), every statement from the raw inputs

Texts with every statement confirmed: 50 / 50

| statement | checked | confirmed |
|---|---|---|
| link: direct | 14 | 14 |
| link: label | 57 | 57 |
| link: via artist | 23 | 23 |

Altered copies of the same statements (the check must reject them):

| alteration | altered | rejected |
|---|---|---|
| label size +1 | 57 | 57 |
| play count +1 | 94 | 94 |

## Problems

none
