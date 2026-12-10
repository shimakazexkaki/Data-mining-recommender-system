# KG-only's evidence vs. KG match's evidence with the same ranker (validation, 5-fold, E1)

Ranker for every arm: LightGBM LambdaRank, kg_match_tune.PARAMS with num_leaves=15, min_data_in_leaf=200, lambdarank_truncation_level=20, 400 trees (the time-valid KG match's choice, reports/nested/kg_match_dated_val.json), no monotone constraints, no B4 start. Folds: kg_match.fold_of, out of fold. Differences: paired bootstrap over questions (2,000, seed 2026).

| method | features | same ranker | HR@10 | NDCG@10 |
|---|---|---|---|---|
| KG-only rule (sum of path scores) | 1 | no (hand-set rule) | 0.3460 | 0.2200 |
| paths | 18 | yes | 0.3775 | 0.2485 |
| KG match | 6 | yes | 0.4694 | 0.3109 |
| both | 24 | yes | 0.5017 | 0.3395 |
| KG match, frozen (monotone constraints) | 6 | no (constraints) | 0.4552 | 0.3062 |

| comparison | what it isolates | HR@10 difference [95% CI] | NDCG@10 difference [95% CI] |
|---|---|---|---|
| KG match - paths | controlled: same ranker, only the evidence changes | +0.0919 [0.0777, 0.1061] | +0.0624 [0.0527, 0.0719] |
| paths - KG-only rule | learning on the same evidence | +0.0315 [0.0211, 0.0414] | +0.0285 [0.023, 0.0339] |
| both - KG match | do the paths add to KG match? | +0.0323 [0.0216, 0.0427] | +0.0286 [0.0227, 0.0347] |
| KG match - KG match, frozen | no monotone constraints vs. the frozen method | +0.0142 [0.0061, 0.0227] | +0.0047 [-0.0, 0.0092] |

Path features (18): shown paths: 1 step: band membership; shown paths: 1 step: co-credit or collaboration; shown paths: 1 step: family or partner (too rare to measure); shown paths: 2 steps: both band memberships; shown paths: 2 steps: both co-credits; shown paths: 2 steps: other links through an artist; shown paths: label: released on the same label; shown paths: label: contract or ownership (signed by, founded, ...); kg score (sum of shown paths); best path score; ln(1 + all paths found); has a path; kg rank; kg score / max in question; question: candidates with a path; question: max kg score; ln(1 + artist edges); ln(1 + label edges).

KG match features (6): link_direct, link_via_artist, link_via_label, script_own, script_nb, script_lab.

Check: the KG-only rule rebuilt from the path features gives the committed kg_only_val.jsonl top ten for 3743 of 3743 questions.
