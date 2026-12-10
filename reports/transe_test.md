# TransE on test, 6 seeds

Written by `scripts/transe_test_eval.py`. Setting: the final one chosen on validation (`reports/nested/transe_val.json`): dim 128, margin 2, epoch 100, knn10. The test KG is cut at 2025-07-01 (`ok_strict`). Only the seed changes; no seed is picked by its test score. Seed 2026 is the seed of the validation run.

Validation, for reference: nested 5-fold HR@10 0.2688, NDCG@10 0.1538.

| seed | HR@10 | NDCG@10 |
|---|---|---|
| 1 | 0.2763 | 0.1536 |
| 2 | 0.2653 | 0.1511 |
| 3 | 0.2675 | 0.1546 |
| 4 | 0.2678 | 0.1500 |
| 5 | 0.2601 | 0.1498 |
| 2026 | 0.2664 | 0.1520 |
| **mean ± sd** | **0.2672 ± 0.0053** | **0.1518 ± 0.0019** |
| min–max | 0.2601–0.2763 | 0.1498–0.1546 |

## Against other methods (test)

TransE = per question, the mean over the 6 seeds (seed 2026 alone in the last column), minus the other method's committed test predictions; 95% CI: bootstrap over questions (2,000 resamples, seed 2026).

| method | its HR@10 | its NDCG@10 | TransE mean minus it: HR@10 [95% CI] | NDCG@10 [95% CI] | seed 2026 minus it: HR@10 [95% CI] |
|---|---|---|---|---|---|
| KG-only | 0.3386 | 0.2105 | -0.0714 [-0.0842, -0.0596] | -0.0587 [-0.0673, -0.0507] | -0.0722 [-0.0862, -0.0588] |
| KG match | 0.5517 | 0.3554 | -0.2845 [-0.3001, -0.2686] | -0.2036 [-0.2146, -0.1929] | -0.2853 [-0.3028, -0.2686] |
| B4 | 0.6559 | 0.4178 | -0.3887 [-0.4066, -0.3703] | -0.2659 [-0.2793, -0.2531] | -0.3895 [-0.4084, -0.3701] |
