# KG-only on validation: paths per candidate and relation weights

466,144 paths (after the hub filter) for 79,024 of 374,300 question-candidate pairs.

| relation weights | paths kept per candidate | HR@10 |
|---|---|---|
| hand-set (paper) | 1 | 0.345 |
| hand-set (paper) | 2 | 0.344 |
| hand-set (paper) | 3 | 0.346 (same top ten as the committed kg_only_val: 3743/3743) |
| hand-set (paper) | 5 | 0.345 |
| hand-set (paper) | 10 | 0.344 |
| hand-set (paper) | all | 0.344 |
| uniform | 3 | 0.344 |
| uniform | all | 0.343 |
| uniform, label paths 0.6 | 3 | 0.341 |
| uniform, label paths 0.6 | all | 0.342 |
