"""cf_kg_ltr_tune: train and check the learned CF + KG ranker on validation (README experiment 12).

Model: LightGBM LambdaRank (optimises NDCG@10), one group of 100 candidates per question, features from
cf_kg_ltr_rank.py. It starts from B4: the model's output is added to INIT_SCALE x B4's z-score, so it only learns
corrections. The settings are fixed in the code: INIT_SCALE was picked on validation from {no B4 start, 2, 8} while
the method was designed; PARAMS and early stopping were not searched (README experiment 12).

Uses only validation (answers_val is the only answer file read). Three checks, then the final models:
  1. 5-fold cross-validation over all 3,743 validation questions: every question is ranked by a model that never saw
     it (early stopping on 20% of the training folds). Out-of-fold predictions -> outputs/predictions/
     cf_kg_ltr_<features>_cv_val.jsonl, compared with B4 by paired bootstrap (2,000 resamples, seed 2026, as
     eval_subset.py and cf_kg_hybrid_tune.py).
  2. The team's usual check: train on the 2,743 questions outside the first 1,000 (rank_data.select_questions),
     score the first 1,000 once -> outputs/predictions/cf_kg_ltr_<features>_1000_val.jsonl.
  3. --ablation: the cross-validation of 1. for groups of features added on top of B4, and for clean_kg_match without
     its features that read genres, area, era or type (no timestamps, README section 7, known issue 5): first only
     the candidate's own 4, then all 10 (also those of its KG neighbours and label mates).
  Final models: all 3,743 questions (2,995 to fit, 748 to decide when to stop) -> reports/cf_kg_ltr_<features>_model.txt,
  read by cf_kg_ltr_rank.py.
Reports: reports/cf_kg_ltr_tuning_val.md / .json. Never touches test.

usage:
  python scripts/cf_kg_ltr_tune.py                 # clean, full and clean_kg_match, about 5 minutes on a laptop CPU
  python scripts/cf_kg_ltr_tune.py --ablation      # also the feature-group table, about 5 minutes more
"""
import argparse
import json
import math
import os
import random
import sys
import time

import lightgbm as lgb
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cf_kg_hybrid_tune as ht  # noqa: E402  (paired bootstrap, same as eval_subset.py)
import cf_kg_ltr_rank as lr  # noqa: E402
import rank_data as rd  # noqa: E402

PARAMS = dict(objective="lambdarank", metric="ndcg", eval_at=[10], learning_rate=0.03, num_leaves=15,
              min_data_in_leaf=200, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
              lambdarank_truncation_level=20, seed=2026, deterministic=True, force_row_wise=True, num_threads=4,
              verbose=-1)
MAX_ROUNDS, EARLY_STOP, ES_SHARE, FOLDS, FOLD_SEED = 2000, 100, 0.2, 5, 2026
UNDATED = [f"kg match: {f}" for f in ("genre_own", "area_own", "era_own", "type_own")]   # as kg_match_tune.py
UNDATED_ALL = UNDATED + [f"kg match: {a}_{w}" for a in ("genre", "area", "era") for w in ("nb", "lab")]
ABLATION = [("B4 + cf features only", ["cf"], ()),
            ("+ kg (path features, edge counts)", ["cf", "kg"], ()),
            ("+ kg + cf_over_kg", ["cf", "kg", "cf_over_kg"], ()),
            ("+ kg + endpoints", ["cf", "kg", "endpoints"], ()),
            ("+ kg + confirm", ["cf", "kg", "confirm"], ()),
            ("clean = + kg + cf_over_kg + endpoints + confirm", "clean", ()),
            ("full = clean + popularity, genres, area", "full", ()),
            ("+ kg_match only (no kg, cf_over_kg, endpoints, confirm)", ["cf", "kg_match"], ()),
            ("clean_kg_match = clean + kg_match", "clean_kg_match", ()),
            ("clean_kg_match without the candidate's own genres, area, era, type", "clean_kg_match", UNDATED),
            ("clean_kg_match without any genres, area, era, type (also of KG neighbours and label mates)",
             "clean_kg_match", UNDATED_ALL)]


def train(qs, cols, rows, init, label):
    """early stopping on ES_SHARE of qs (fixed shuffle), trained on the rest"""
    order = list(qs)
    random.Random(FOLD_SEED).shuffle(order)
    k = int(len(order) * ES_SHARE)

    def ds(Q):
        X = np.vstack([rows[q["qid"]][:, cols] for q in Q])
        y = np.concatenate([label[q["qid"]] for q in Q])
        return lgb.Dataset(X, y, group=[len(q["candidates"]) for q in Q],
                           init_score=np.concatenate([init[q["qid"]] for q in Q]))
    return lgb.train(PARAMS, ds(order[k:]), MAX_ROUNDS, valid_sets=[ds(order[:k])],
                     callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False)])


def scores(model, Q, cols, rows, init):
    return {q["qid"]: model.predict(rows[q["qid"]][:, cols], num_iteration=model.best_iteration) + init[q["qid"]]
            for q in Q}


def hit_ndcg(Q, sc, ans):
    h, n = [], []
    for q in Q:
        top = lr.rank(q, sc[q["qid"]])[:10]
        a = ans[q["qid"]]
        h.append(1.0 if a in top else 0.0)
        n.append(1 / math.log2(top.index(a) + 2) if a in top else 0.0)
    return h, n


def write_predictions(path, Q, sc):
    with open(path, "w", encoding="utf-8") as f:
        for q in sorted(Q, key=lambda x: x["qid"]):
            f.write(json.dumps({"qid": q["qid"], "ranking": lr.rank(q, sc[q["qid"]])[:10]}) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", nargs="?", default=".")
    ap.add_argument("--ablation", action="store_true", help="also cross-validate each feature group")
    args = ap.parse_args()
    R, t0 = args.root, time.time()
    allq = rd.load_questions(R, "val")
    ans = {}
    with open(f"{R}/data/answer_key/answers_val.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            ans[r["qid"]] = r["positive"]
    ctx = lr.Context(R, "val", allq)
    rows = {q["qid"]: ctx.rows(q) for q in allq}
    init = {q["qid"]: ctx.init_score(q) for q in allq}
    label = {q["qid"]: np.array([1.0 if c == ans[q["qid"]] else 0.0 for c in q["candidates"]]) for q in allq}
    print(f"features ready ({time.time() - t0:.0f} s)", flush=True)

    b4_sc = {q["qid"]: np.array([ctx.cf[q["qid"]][c] for c in q["candidates"]]) for q in allq}
    first = rd.select_questions(allq, 1000)
    first_ids = {q["qid"] for q in first}
    rest = [q for q in allq if q["qid"] not in first_ids]
    shuffled = list(allq)
    random.Random(FOLD_SEED).shuffle(shuffled)
    folds = [shuffled[i::FOLDS] for i in range(FOLDS)]

    def crossval(cols):
        oof = {}
        for k in range(FOLDS):
            model = train([q for j in range(FOLDS) if j != k for q in folds[j]], cols, rows, init, label)
            oof.update(scores(model, folds[k], cols, rows, init))
        return oof

    def summary(Q, sc):
        h, n = hit_ndcg(Q, sc, ans)
        bh, bn = hit_ndcg(Q, b4_sc, ans)
        return {"HR@10": ht.mean(h), "NDCG@10": ht.mean(n), "vs_B4": ht.paired(h, n, bh, bn),
                "gained_vs_B4": int(sum(a > b for a, b in zip(h, bh))), "lost_vs_B4": int(sum(a < b for a, b in zip(h, bh)))}

    out = {"settings": {"params": PARAMS, "init_scale": lr.INIT_SCALE, "max_rounds": MAX_ROUNDS,
                        "early_stopping": EARLY_STOP, "early_stopping_share": ES_SHARE, "folds": FOLDS,
                        "fold_seed": FOLD_SEED, "lightgbm": lgb.__version__, "kg_match_code": lr.kg_match_code()},
           "B4": {"cv_all_val": dict(zip(("HR@10", "NDCG@10"), map(ht.mean, hit_ndcg(allq, b4_sc, ans)))),
                  "first_1000": dict(zip(("HR@10", "NDCG@10"), map(ht.mean, hit_ndcg(first, b4_sc, ans))))},
           "cv_all_val": {}, "first_1000": {}, "ablation_cv": {}, "final_models": {}}
    os.makedirs(f"{R}/outputs/predictions", exist_ok=True)
    for fs in lr.FEATURE_SETS:
        cols, names = lr.columns(fs)
        oof = crossval(cols)
        out["cv_all_val"][fs] = summary(allq, oof)
        write_predictions(f"{R}/outputs/predictions/cf_kg_ltr_{fs}_cv_val.jsonl", allq, oof)
        m = train(rest, cols, rows, init, label)
        sc = scores(m, first, cols, rows, init)
        out["first_1000"][fs] = summary(first, sc)
        write_predictions(f"{R}/outputs/predictions/cf_kg_ltr_{fs}_1000_val.jsonl", first, sc)
        final = train(allq, cols, rows, init, label)
        final.save_model(f"{R}/reports/cf_kg_ltr_{fs}_model.txt", num_iteration=final.best_iteration)
        gain = final.feature_importance("gain", iteration=final.best_iteration)
        tot = float(gain.sum()) or 1.0
        out["final_models"][fs] = {"features": names, "rounds": int(final.best_iteration),
                                   "gain_share": {n: round(float(g) / tot, 4) for n, g in
                                                  sorted(zip(names, gain), key=lambda t: -t[1])}}
        print(f"{fs}: cv {out['cv_all_val'][fs]['HR@10']}/{out['cv_all_val'][fs]['NDCG@10']}, "
              f"first 1,000 {out['first_1000'][fs]['HR@10']}/{out['first_1000'][fs]['NDCG@10']} ({time.time() - t0:.0f} s)",
              flush=True)
    if args.ablation:
        for label_txt, groups, drop in ABLATION:
            cols, _ = lr.columns(groups, drop)
            out["ablation_cv"][label_txt] = summary(allq, crossval(cols))
            print(f"ablation {label_txt}: {out['ablation_cv'][label_txt]['HR@10']} ({time.time() - t0:.0f} s)", flush=True)

    with open(f"{R}/reports/cf_kg_ltr_tuning_val.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    write_md(R, out)
    print(f"-> reports/cf_kg_ltr_tuning_val.json and .md, models reports/cf_kg_ltr_<features>_model.txt "
          f"({time.time() - t0:.0f} s)")


def write_md(R, out):
    def row(name, r):
        v = r["vs_B4"]
        return (f"| {name} | {r['HR@10']:.4f} | {r['NDCG@10']:.4f} | {v['HR@10_diff']:+.4f} {v['HR@10_diff_ci95']} | "
                f"{v['NDCG@10_diff']:+.4f} {v['NDCG@10_diff_ci95']} | {r['gained_vs_B4']}／{r['lost_vs_B4']} |")
    head = ("| version | HR@10 | NDCG@10 | HR@10 vs B4 [95% CI] | NDCG@10 vs B4 [95% CI] | gained／lost vs B4 |\n"
            "|---|---|---|---|---|---|")
    b = out["B4"]
    L = ["# Learned CF + KG ranker on validation", "",
         "Written by `scripts/cf_kg_ltr_tune.py`. LightGBM LambdaRank that starts from B4 and learns corrections; "
         "fixed hyper-parameters (see the json). Only validation answers are used; test is never touched.", "",
         "## 1. 5-fold cross-validation over all 3,743 validation questions (out-of-fold)", "", head,
         f"| B4 | {b['cv_all_val']['HR@10']:.4f} | {b['cv_all_val']['NDCG@10']:.4f} | — | — | — |"]
    L += [row(fs, r) for fs, r in out["cv_all_val"].items()]
    L += ["", "## 2. Trained on the 2,743 questions outside the first 1,000, scored once on the first 1,000", "", head,
          f"| B4 | {b['first_1000']['HR@10']:.4f} | {b['first_1000']['NDCG@10']:.4f} | — | — | — |"]
    L += [row(fs, r) for fs, r in out["first_1000"].items()]
    if out["ablation_cv"]:
        L += ["", "## 3. Feature groups (5-fold cross-validation, all validation)", "", head]
        L += [row(name, r) for name, r in out["ablation_cv"].items()]
    L += ["", "## 4. Final models (all validation: 80% to fit, 20% to decide when to stop): share of the split gain, top 12", ""]
    for fs, m in out["final_models"].items():
        top = list(m["gain_share"].items())[:12]
        L += [f"- **{fs}** ({m['rounds']} rounds): " + ", ".join(f"{n} {g:.0%}" for n, g in top)]
    with open(f"{R}/reports/cf_kg_ltr_tuning_val.md", "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
