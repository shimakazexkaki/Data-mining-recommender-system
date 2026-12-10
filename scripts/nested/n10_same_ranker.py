"""n10_same_ranker: KG-only's evidence and KG match's evidence with the same ranker (E1, after the 12/10 reviews).
Validation only.

The report's headline pair, KG match vs. KG-only, changes two things at once: the evidence (6 dated KG match features vs.
the stored paths) and the ranker (a learned LambdaRank vs. a hand-set sum of path scores). Reviewer R2 (12/10) asked for
a comparison that changes only the evidence. Here every arm uses one ranker and one training protocol; only the input
features change.

Ranker, the same for every arm: LightGBM LambdaRank with kg_match_tune.PARAMS and the setting of the time-valid KG match
(reports/nested/kg_match_dated_val.json: num_leaves, min_data_in_leaf and lambdarank_truncation_level of
all_pick_setting, and the number of trees of all_pick), no B4 start and no monotone constraints (some path features,
such as the KG rank, fall as the evidence grows, so a constraint cannot be set the same way for every arm). Folds:
kg_match.fold_of; each question is scored by the model trained on the other 4 folds (out of fold).
Arms (all dated: KG cut at 2025-01-01, 2024 plays):
  paths      the 18 "kg" features of CF+KG (cf_kg_ltr_rank.GROUPS["kg"]): the stored paths (number per edge group,
             sum and best path score, all paths found), the KG rank and score, and the candidate's artist and label
             edge counts. KG-only's rule ranks by one of them (the sum of the path scores).
  KG match   the 6 dated KG match features (3 links, 3 name scripts) with the time-valid constants (niche, kappa and
             label_max of all_pick_setting), as scripts/kg_match_dated.py
  both       the 24 together
References, not the same ranker: KG-only's rule (sum of path scores, ties by md5; committed HR@10 0.3460) and the
time-valid KG match as frozen (with monotone constraints; outputs/predictions/kg_match_dated_val.jsonl).
Reported: HR@10 and NDCG@10 out of fold, and paired differences (bootstrap over questions, 2,000, seed 2026, as
eval_subset.py):
  KG match - paths            the controlled comparison: same ranker, only the evidence changes
  paths - KG-only rule        what learning adds on the same evidence
  both - KG match             whether the paths add anything to KG match's evidence
  KG match - KG match frozen  this ranker without the monotone constraints vs. the frozen method
Checks: the KG-only rule rebuilt from the features gives the committed kg_only_val.jsonl top ten; the frozen file
covers every question.
Features come from the caches of n6_cf_kg.py (rows of the current upstream settings) and n4_kg_match.py
(kgm_X_val_*.npy) in work/nested_cache/, or are rebuilt (a few minutes). Writes reports/nested/same_ranker_val.md (+ .json).
usage: python -X utf8 scripts/nested/n10_same_ranker.py [--quick]     (--quick: 2 folds, to reports/nested/quick/)
"""
import argparse
import json
import os

import lightgbm as lgb
import numpy as np

import common as C
import cf_kg_ltr_rank as lr  # noqa: E402
import kg_match as km  # noqa: E402
import kg_match_tune as kt  # noqa: E402
import n4_kg_match as n4
import n6_cf_kg as n6


def chosen():
    """the setting and number of trees of the time-valid KG match (README 3.6, item 5)"""
    path = f"{C.ROOT}/reports/nested/kg_match_dated_val.json"
    if not os.path.exists(path):
        raise SystemExit(f"{path} is missing: run python -X utf8 scripts/nested/n4_kg_match.py --dated first")
    d = json.load(open(path, encoding="utf-8"))
    if d["features"] != n4.DATED:
        raise SystemExit(f"{path} was made with other features: {d['features']}")
    return d["all_pick_setting"], int(d["all_pick"][1])


def train(X, pos, s, rounds):
    """LambdaRank with kg_match_tune.PARAMS and the ranker settings of s, no monotone constraints, no B4 start"""
    y = np.zeros(X.shape[:2])
    y[np.arange(len(pos)), pos] = 1
    params = dict(kt.PARAMS, num_leaves=s["num_leaves"], min_data_in_leaf=s["min_data_in_leaf"],
                  lambdarank_truncation_level=s["lambdarank_truncation_level"])
    return lgb.train(params, lgb.Dataset(X.reshape(-1, X.shape[2]), y.ravel(), group=[X.shape[1]] * len(X)), rounds)


def out_of_fold(val, X, s, rounds, folds, name):
    S = np.zeros(X.shape[:2])
    for k in folds:
        tr, te = val.fold != k, val.fold == k
        m = train(X[tr], val.pos[tr], s, rounds)
        S[te] = m.predict(X[te].reshape(-1, X.shape[2])).reshape(-1, X.shape[1])
        C.log(f"{name}: fold {k} done")
    return S


def top_ten(val, S):
    """candidates of every question by score, ties by md5 (the tie order of C.Val)"""
    return [[val.qs[i]["candidates"][j] for j in np.lexsort((val.tie[i], -S[i]))[:10]] for i in range(val.n)]


def from_file(val, stem):
    """(hit, ndcg) of a committed top-ten file, in validation order"""
    with open(f"{C.ROOT}/outputs/predictions/{stem}_val.jsonl", encoding="utf-8") as f:
        top = {r["qid"]: r["ranking"][:10] for r in map(json.loads, f)}
    missing = [q for q in val.qids if q not in top]
    if missing:
        raise SystemExit(f"outputs/predictions/{stem}_val.jsonl misses {len(missing)} validation questions")
    r = [top[q].index(val.answer[q]) + 1 if val.answer[q] in top[q] else 101 for q in val.qids]
    return C.hit_ndcg(r), top


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="first 2 folds only, to check that it runs")
    args = ap.parse_args()
    s, rounds = chosen()
    val = C.Val()
    rows, _ = n6.Features(val).rows(n6.UP_NOW)                      # questions x 100 x cf_kg_ltr_rank.ALL_FEATURES
    path_cols, path_names = lr.columns(["kg"])
    Xm = n4.features(val, s, {})[:, :, [km.FEATURES.index(f) for f in n4.DATED]]
    arms = {"paths": rows[:, :, path_cols], "KG match": Xm,
            "both": np.concatenate([rows[:, :, path_cols], Xm], axis=2)}
    C.log(f"features: paths {arms['paths'].shape[2]}, KG match {Xm.shape[2]}, both {arms['both'].shape[2]}")

    # the KG-only rule from the same features: the sum of the path scores
    rule = rows[:, :, lr.ALL_FEATURES.index("kg score (sum of shown paths)")]
    with open(f"{C.ROOT}/outputs/predictions/kg_only_val.jsonl", encoding="utf-8") as f:
        committed = {r["qid"]: r["ranking"][:10] for r in map(json.loads, f)}
    same = sum(t == committed[q] for t, q in zip(top_ten(val, rule), val.qids))
    checks = [f"Check: the KG-only rule rebuilt from the path features gives the committed kg_only_val.jsonl top ten for "
              f"{same} of {val.n} questions."]
    C.log(checks[0])

    folds = range(2) if args.quick else range(C.FOLDS)
    mask = np.isin(val.fold, list(folds))
    res = {"KG-only rule": C.hit_ndcg(val.answer_rank(rule))}
    frozen, _ = from_file(val, "kg_match_dated")
    res["KG match, frozen"] = frozen
    for name, X in arms.items():
        res[name] = C.hit_ndcg(val.answer_rank(out_of_fold(val, X, s, rounds, folds, name)))
    res = {k: (h[mask], n[mask]) for k, (h, n) in res.items()}

    pairs = [("KG match", "paths", "controlled: same ranker, only the evidence changes"),
             ("paths", "KG-only rule", "learning on the same evidence"),
             ("both", "KG match", "do the paths add to KG match?"),
             ("KG match", "KG match, frozen", "no monotone constraints vs. the frozen method")]
    q_note = f" QUICK: folds {list(folds)} only ({int(mask.sum())} questions)." if args.quick else ""
    setting = ", ".join(f"{k}={s[k]}" for k in ("num_leaves", "min_data_in_leaf", "lambdarank_truncation_level"))
    L = ["# KG-only's evidence vs. KG match's evidence with the same ranker (validation, 5-fold, E1)", "",
         f"Ranker for every arm: LightGBM LambdaRank, kg_match_tune.PARAMS with {setting}, {rounds} trees "
         "(the time-valid KG match's choice, reports/nested/kg_match_dated_val.json), no monotone constraints, no B4 start. "
         "Folds: kg_match.fold_of, out of fold. Differences: paired bootstrap over questions (2,000, seed 2026)." + q_note, "",
         "| method | features | same ranker | HR@10 | NDCG@10 |", "|---|---|---|---|---|",
         f"| KG-only rule (sum of path scores) | 1 | no (hand-set rule) | {C.m4(res['KG-only rule'][0]):.4f} | "
         f"{C.m4(res['KG-only rule'][1]):.4f} |"]
    for name, X in arms.items():
        L.append(f"| {name} | {X.shape[2]} | yes | {C.m4(res[name][0]):.4f} | {C.m4(res[name][1]):.4f} |")
    L += [f"| KG match, frozen (monotone constraints) | 6 | no (constraints) | {C.m4(frozen[0][mask]):.4f} | "
          f"{C.m4(frozen[1][mask]):.4f} |", "",
          "| comparison | what it isolates | HR@10 difference [95% CI] | NDCG@10 difference [95% CI] |", "|---|---|---|---|"]
    out = {"setting": s, "trees": rounds, "path_features": path_names, "kg_match_features": n4.DATED,
           "questions": int(mask.sum()), "results": {k: {"HR@10": C.m4(h), "NDCG@10": C.m4(n)} for k, (h, n) in res.items()},
           "comparisons": {}}
    for a, b, what in pairs:
        d = C.compare(res[a], res[b])
        out["comparisons"][f"{a} - {b}"] = d
        L.append(f"| {a} - {b} | {what} | {d['HR@10_diff']:+.4f} {d['HR@10_diff_ci95']} | "
                 f"{d['NDCG@10_diff']:+.4f} {d['NDCG@10_diff_ci95']} |")
    L += ["", f"Path features ({len(path_names)}): " + "; ".join(path_names) + ".", "",
          "KG match features (6): " + ", ".join(n4.DATED) + "."] + [""] + checks
    out["checks"], out["environment"] = checks, C.environment()
    o = C.out_dir(args.quick)
    C.write(os.path.join(o, "same_ranker_val.md"), L, os.path.join(o, "same_ranker_val.json"), out)


if __name__ == "__main__":
    main()
