"""n1_b4: nested 5-fold cross-validation of B4's settings (README 3.6, item 1). Validation only.

The 62 settings of b4_tune_on_validation.py, scored per question once with the ranking code of b4_cf_rank.py (B4 does
not train on answers, so a question's score does not depend on which fold it is in). Each outer fold chooses the
setting with the best HR@10, then NDCG@10, on the other 4 folds (the rule of b4_tune_on_validation.py).

Check: the current setting (b4_cf_rank.DEFAULTS) must give the committed validation HR@10 0.7160 / NDCG@10 0.4798.
Writes reports/nested/b4_val.md and .json; caches the per-question hits in work/nested_cache/b4_grid_val.npz.
usage: python -X utf8 scripts/nested/n1_b4.py [--quick]
"""
import argparse
import math
import os

import numpy as np

import common as C
import b4_cf_rank as b4  # noqa: E402  (common.py put scripts/ on the path)


def grid(quick):
    for weight in ("binary", "log"):
        for alpha in (0.0, 0.5, 1.0, 1.5, 2.0):
            for beta in (0.0, 0.5, 1.0, 1.5, 2.0):
                if not quick or (weight == "binary" and alpha in (1.0, 1.5) and beta in (1.5, 2.0)):
                    yield ("itemknn", weight, alpha, beta, "-")
            if alpha == 0.0:
                for k in (20, 50, 100, 200, 500, 0):
                    if not quick or (weight == "binary" and k == 200):
                        yield ("userknn", weight, "-", "-", k or "all")


def per_question(val, quick):
    path = C.cache_path("b4_grid_val_quick.npz" if quick else "b4_grid_val.npz")
    if os.path.exists(path):
        z = np.load(path, allow_pickle=True)
        return {tuple(c): (h, n) for c, h, n in zip(z["configs"], z["hit"], z["ndcg"])}
    configs = list(grid(quick))
    out = {}
    for weight in ("binary", "log"):
        todo = [c for c in configs if c[1] == weight]
        if not todo:
            continue
        X, users, artists = b4.load_matrix(C.ROOT, weight)
        sc = b4.Scorer(X, users, artists)
        grams = {}
        for c in todo:
            algo, _, alpha, beta, k = c
            a = 0.0 if algo == "userknn" else alpha  # userknn uses the alpha-0 gram, as b4_tune_on_validation.py
            if a not in grams:
                grams = {a: b4.gram(X, a)}
            G = b4.g_itemknn(grams[a], X, beta) if algo == "itemknn" else b4.g_userknn(grams[a], X, 0 if k == "all" else k)
            h, n = np.zeros(val.n), np.zeros(val.n)
            for i, q in enumerate(val.qs):
                ranking, _ = sc.rank(G, q)
                a_ = val.answer[q["qid"]]
                if a_ in ranking:
                    h[i], n[i] = 1.0, 1 / math.log2(ranking.index(a_) + 2)
            out[c] = (h, n)
            C.log(f"B4 {C.fmt(c)}: HR@10 {C.m4(h):.4f} NDCG@10 {C.m4(n):.4f}")
    configs = list(out)
    np.savez(path, configs=np.array(configs, dtype=object), hit=np.array([out[c][0] for c in configs]),
             ndcg=np.array([out[c][1] for c in configs]))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="5 settings only, to check that the script runs")
    args = ap.parse_args()
    val = C.Val()
    perq = per_question(val, args.quick)
    d = b4.DEFAULTS
    current = ((d["algo"], d["weight"], d["alpha"], d["beta"], "-") if d["algo"] == "itemknn"
               else (d["algo"], d["weight"], "-", "-", d["k"] or "all"))
    cur = perq[current]
    check = (C.m4(cur[0]), C.m4(cur[1]))
    C.log(f"check: current setting {C.fmt(current)} gives HR@10 {check[0]} NDCG@10 {check[1]} (committed 0.716 / 0.4798)")
    picks, nested, all_pick = C.nested_rule_based(val, perq, C.hr_then_ndcg, current)
    extra = ["Setting = algorithm, weight, alpha, beta, k (- = not used by that algorithm).", "",
             f"Check: the current setting gives HR@10 {check[0]:.4f} / NDCG@10 {check[1]:.4f} on all validation "
             "(reports/b4_tuning_val.md: 0.716 / 0.4798).", "",
             "Best 5 settings on each outer fold's other 4 folds (HR@10, NDCG@10):", ""]
    for k in range(C.FOLDS):
        inner = val.fold != k
        top = sorted(perq, key=lambda c: C.hr_then_ndcg(*perq[c], inner), reverse=True)[:5]
        extra.append(f"- fold {k}: " + "; ".join(f"{C.fmt(c)} {C.hr_then_ndcg(*perq[c], inner)}" for c in top))
    order = sorted(perq, key=lambda c: C.hr_then_ndcg(*perq[c], np.ones(val.n, bool)), reverse=True)
    extra += [""] + C.cv_table(val, [(C.fmt(c), *perq[c], c == all_pick, c == current) for c in order],
                               "HR@10, then NDCG@10; B4 is not trained, so this is its score on all validation questions")
    L, diff = C.summary_lines("B4: nested choice of the setting (62 settings)", val, picks, nested, cur, current,
                              all_pick, extra)
    o = C.out_dir(args.quick)
    C.write(os.path.join(o, "b4_val.md"), L, os.path.join(o, "b4_val.json"),
            {"current": current, "picks": picks, "all_pick": all_pick, "check_current_all_val": check,
             "nested": {"HR@10": C.m4(nested[0]), "NDCG@10": C.m4(nested[1])},
             "current_same_questions": {"HR@10": C.m4(cur[0]), "NDCG@10": C.m4(cur[1])},
             "nested_minus_current": diff, "settings": len(perq), "environment": C.environment()})


if __name__ == "__main__":
    main()
