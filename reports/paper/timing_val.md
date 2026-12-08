# Time to score all 3,743 validation questions (one run each, inputs loaded inside the time)

CPU: Intel64 Family 6 Model 165 Stepping 2, GenuineIntel | Python 3.12.4

| method | seconds | ms per question | same top ten as committed |
|---|---|---|---|
| B4 (item-kNN) | 6.8 | 1.8 | 3743/3743 |
| KG-only (sum of stored paths) | 1.0 | 0.3 | 3743/3743 |
| KG match (16 features + evidence texts) | 126.4 | 33.8 | 3743/3743 |
| CF+KG (49 features) | 161.5 | 43.1 | n/a (final model on val: pipeline check) |
| CF+KG time-valid (39 features) | 155.1 | 41.4 | n/a (final model on val: pipeline check) |
