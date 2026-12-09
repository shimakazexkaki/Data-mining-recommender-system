# Pool size (validation, 3,743 questions, learned rankers out of fold): answer + the first P-1 negatives; hit = answer in the top P/10

| pool | budget | random | KG-only | KG match | B4 | CF+KG | time-valid | CF+KG - B4 | time-valid - B4 |
|---|---|---|---|---|---|---|---|---|---|
| 20 | top 2 | 0.100 | 0.337 | 0.559 | 0.668 | 0.701 | 0.689 | +0.032 [+0.022, +0.042] | +0.021 [+0.011, +0.030] |
| 50 | top 5 | 0.100 | 0.343 | 0.575 | 0.702 | 0.735 | 0.726 | +0.033 [+0.022, +0.043] | +0.024 [+0.014, +0.034] |
| 100 | top 10 | 0.100 | 0.346 | 0.588 | 0.716 | 0.746 | 0.735 | +0.030 [+0.020, +0.039] | +0.019 [+0.010, +0.028] |
