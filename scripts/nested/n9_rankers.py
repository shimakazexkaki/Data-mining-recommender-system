"""n9_rankers: why LambdaRank? The CF+KG features with three kinds of learner, 5-fold cross-validation on validation.
Validation only (12/08 reviewers R2 and R3 asked why the ranker is LightGBM LambdaRank).

Same features (cf_kg_ltr_rank.columns(version), built as cf_kg_ltr_tune.py builds them), same folds (kg_match.fold_of),
each fold's model trained on the other 4 folds:
  lambdarank   the frozen learner: LightGBM LambdaRank starting from 2 x z(B4), early stopping on 20% of the training
               questions (cf_kg_ltr_tune.PARAMS; scripts/nested/n6_cf_kg.train)
  binary       the same LightGBM settings and early stopping, but a pointwise objective: each candidate is a yes/no
               example (binary log-loss), starting from the average (B4 enters through its features: a B4 start makes
               the log-loss first shift every score down, so early stopping on NDCG@10 stops at once and returns B4)
  logistic     L2-regularised logistic regression on the same features, standardised on the training folds
               (cf_kg_hybrid_tune.fit_logistic, C = 1); B4 enters only through its features
  B4           B4 alone (the order of its scores), for reference
This is a plain comparison of learners at their usual settings (no tuning of the alternatives), not a nested choice.
Reported: HR@10 / NDCG@10 out of fold, and each learner minus LambdaRank and minus B4 (paired bootstrap, 2,000, seed 2026).
Writes reports/nested/rankers_val.md (+ .json). Uses the cached features of n6_cf_kg.py (work/nested_cache/) when
they are there.
usage: python -X utf8 scripts/nested/n9_rankers.py [--versions clean_kg_match_no_undated clean_kg_match] [--quick]
"""
import argparse
import os
import random

import lightgbm as lgb
import numpy as np

import common as C
import cf_kg_hybrid_tune as ht  # noqa: E402
import cf_kg_ltr_rank as lr  # noqa: E402
import cf_kg_ltr_tune as lt  # noqa: E402
import n6_cf_kg as n6


def train_binary(rows, z, val, idx, cols):
    """n6_cf_kg.train with objective binary, no B4 start (same params, early stopping on NDCG@10)"""
    order = list(idx)
    random.Random(lt.FOLD_SEED).shuffle(order)
    k = int(len(order) * lt.ES_SHARE)
    params = dict(lt.PARAMS, objective="binary")
    params.pop("lambdarank_truncation_level", None)

    def ds(Q):
        Q = np.array(Q)
        y = np.zeros((len(Q), rows.shape[1]))
        y[np.arange(len(Q)), val.pos[Q]] = 1
        return lgb.Dataset(rows[Q][:, :, cols].reshape(-1, len(cols)), y.ravel(), group=[rows.shape[1]] * len(Q))
    return lgb.train(params, ds(order[k:]), lt.MAX_ROUNDS, valid_sets=[ds(order[:k])],
                     callbacks=[lgb.early_stopping(lt.EARLY_STOP, verbose=False)])


def logistic(rows, val, tr, te, cols):
    X = rows[tr][:, :, cols].reshape(-1, len(cols))
    mu, sd = X.mean(axis=0), X.std(axis=0)
    sd[sd == 0] = 1.0
    y = np.zeros((len(tr), rows.shape[1]))
    y[np.arange(len(tr)), val.pos[tr]] = 1
    w, b, ok = ht.fit_logistic((X - mu) / sd, y.ravel())
    S = ((rows[te][:, :, cols].reshape(-1, len(cols)) - mu) / sd) @ w + b
    return S.reshape(len(te), rows.shape[1]), ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--versions", nargs="+", default=["clean_kg_match_no_undated"], choices=n6.VERSIONS)
    ap.add_argument("--quick", action="store_true", help="first 2 folds only, to check that it runs")
    args = ap.parse_args()
    val = C.Val()
    rows, z = n6.Features(val).rows(n6.UP_NOW)
    b4 = C.hit_ndcg(val.answer_rank(z))
    folds = range(2) if args.quick else range(C.FOLDS)
    mask = np.isin(val.fold, list(folds))
    L = ["# Why LambdaRank: the CF+KG features with three learners (validation, 5-fold)", "",
         "Out-of-fold scores on the folds of kg_match.fold_of; every learner sees the same features and training "
         "questions. A plain comparison at the usual settings, not a nested choice. Differences: paired bootstrap over "
         "questions (2,000, seed 2026)." + (" QUICK: 2 folds only." if args.quick else ""), ""]
    data = {"environment": C.environment(), "versions": {}}
    for version in args.versions:
        cols = lr.columns(version)[0]
        res = {name: (np.zeros(val.n), np.zeros(val.n)) for name in ("lambdarank", "binary", "logistic")}
        converged, trees = [], []
        for k in folds:
            tr, te = np.where(val.fold != k)[0], np.where(val.fold == k)[0]
            m = n6.train(rows, z, val, tr, cols, n6.CURRENT)
            res["lambdarank"][0][te], res["lambdarank"][1][te] = n6.evaluate(m, rows, z, val, te, cols, n6.CURRENT)
            m = train_binary(rows, z, val, tr, cols)
            trees.append(m.best_iteration)
            S = m.predict(rows[te][:, :, cols].reshape(-1, len(cols)), num_iteration=m.best_iteration).reshape(len(te), -1)
            res["binary"][0][te], res["binary"][1][te] = C.hit_ndcg(val.answer_rank_rows(S, te))
            S, ok = logistic(rows, val, tr, te, cols)
            converged.append(ok)
            res["logistic"][0][te], res["logistic"][1][te] = C.hit_ndcg(val.answer_rank_rows(S, te))
            C.log(f"{version}: fold {k} done")
        res = {n: (h[mask], d[mask]) for n, (h, d) in res.items()}
        res["B4"] = (b4[0][mask], b4[1][mask])
        L += [f"## {version} ({len(cols)} features)", "",
              "| learner | HR@10 | NDCG@10 | HR@10 minus LambdaRank [95% CI] | NDCG@10 minus LambdaRank [95% CI] | "
              "HR@10 minus B4 [95% CI] |", "|---|---|---|---|---|---|"]
        out = {}
        for name in ("lambdarank", "binary", "logistic", "B4"):
            h, n = res[name]
            vl = C.compare((h, n), res["lambdarank"]) if name != "lambdarank" else None
            vb = C.compare((h, n), res["B4"]) if name != "B4" else None
            out[name] = {"HR@10": C.m4(h), "NDCG@10": C.m4(n), "minus_lambdarank": vl, "minus_B4": vb}
            cell_l = (f"{vl['HR@10_diff']:+.4f} {vl['HR@10_diff_ci95']} | {vl['NDCG@10_diff']:+.4f} {vl['NDCG@10_diff_ci95']}"
                      if vl else "— | —")
            cell_b = f"{vb['HR@10_diff']:+.4f} {vb['HR@10_diff_ci95']}" if vb else "—"
            L.append(f"| {name} | {C.m4(h):.4f} | {C.m4(n):.4f} | {cell_l} | {cell_b} |")
        L += ["", f"Logistic regression converged in {sum(converged)} of {len(converged)} folds. Binary LightGBM trees per "
              f"fold (early stopping): {', '.join(map(str, trees))}.", ""]
        data["versions"][version] = out
    o = C.out_dir(args.quick)
    C.write(os.path.join(o, "rankers_val.md"), L, os.path.join(o, "rankers_val.json"), data)


if __name__ == "__main__":
    main()
