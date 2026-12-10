# Time to score all validation questions: the methods timing.py does not cover

One run each in its own process (imports and loading the inputs are inside the time), all CPU threads, as scripts/paper/timing.py. No file is written but this one; data/answer_key/ is not read.

CPU: Intel64 Family 6 Model 141 Stepping 1, GenuineIntel | Python 3.10.7 | 2026-12-10 09:52

| method | seconds | ms per question | same top ten as committed | notes |
|---|---|---|---|---|
| KG match time-valid (6 dated features + links texts) | 84.0 | 22.4 | 3743/3743 | setting {'niche': 1.0, 'kappa': 1.0, 'label_max': 500, 'num_leaves': 15, 'min_data_in_leaf': 200, 'lambdarank_truncation_level': 20}, 400 trees; top-ten items with a links text: 31613 of 37430 |
| TransE (scoring only, final setting) | 46.7 | 12.5 | n/a (random vectors: time only) | 1,402,284 entities x 128, scoring knn10, numpy (torch is not installed here); trained elsewhere (work/transe/ is not on this machine) |
