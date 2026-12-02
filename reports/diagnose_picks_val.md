# What each method picks (val)

| method | questions | HR@10 | picks w/ path | picks in pos 1-10 | HR, ans has path | HR, ans no path |
|---|---|---|---|---|---|---|
| main | 1000 | 0.214 | 54% | 8% | 0.363 (n=496) | 0.067 (n=504) |
| main_hint | 1000 | 0.219 | 59% | 7% | 0.393 (n=496) | 0.048 (n=504) |
| main_kgorder | 1000 | 0.248 | 69% | 14% | 0.454 (n=496) | 0.046 (n=504) |
| main_hint_kgorder | 1000 | 0.252 | 74% | 15% | 0.472 (n=496) | 0.036 (n=504) |
| kg_only1000 | 1000 | 0.360 | 92% | 10% | 0.714 (n=496) | 0.012 (n=504) |

Each method is scored only on the questions in its prediction file; compare methods run on the same subset. 'picks in pos 1-10' uses the question's own random order (~10% = no position bias).
