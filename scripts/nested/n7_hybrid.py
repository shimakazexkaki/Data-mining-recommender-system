"""n7_hybrid: the CF + KG formula hybrids of README experiment 10 with nested 5-fold cross-validation (README 3.6, item 7).
Validation only.

Replaces the split of cf_kg_hybrid_tune.py (choose on 2,743 questions, check on the first 1,000) by the 5 folds of
kg_match.fold_of. Ranking code and grids are those of cf_kg_hybrid_rank.py / cf_kg_hybrid_tune.py:
  fusion lam {0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1}, rrf w {0, 0.1, 0.2, 0.3, 0.5, 1} (k = 10), slots {0, 1, 2, 3}:
  per outer fold, the value with the best HR@10, then NDCG@10, on the other 4 folds;
  logistic regression: fitted on the other 4 folds (same objective and C as cf_kg_hybrid_tune.fit_logistic).
Each method is compared with B4 on all 3,743 questions (paired bootstrap, 2,000 resamples, seed 2026), and every\nvalue of each grid gets its 5-fold table (the final value is the best pooled one).
Check: B4 alone must give the committed validation HR@10 0.716.
Writes reports/nested/hybrid_val.md (+ .json).
usage: python -X utf8 scripts/nested/n7_hybrid.py [--quick]
"""
import argparse
import os

import numpy as np

import common as C
import cf_kg_hybrid_rank as hy  # noqa: E402
import cf_kg_hybrid_tune as ht  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="2 values per grid")
    args = ap.parse_args()
    val = C.Val()
    cf = hy.load_cf(C.ROOT, val.qs)
    kg = hy.load_kg(C.ROOT, "val", val.qids)
    C.log("B4 scores and KG paths loaded")
    p0 = dict(hy.DEFAULTS)

    def perq(method, p):
        h, n = ht.per_question(method, val.qs, cf, kg, p, val.answer)
        return np.array(h), np.array(n)

    b4 = perq("b4", p0)
    kg_only = perq("kg_only", p0)
    C.log(f"check: B4 alone HR@10 {C.m4(b4[0]):.4f} NDCG@10 {C.m4(b4[1]):.4f} (committed 0.716 / 0.4798)")
    rows, data, tables = [], {}, []
    every = np.ones(val.n, bool)
    for method, (key, values) in ht.GRID.items():
        values = values[:2] if args.quick else values
        res = {v: perq(method, {**p0, key: v}) for v in values}
        picks, nested, all_pick = C.nested_rule_based(val, res, C.hr_then_ndcg, p0[key])
        d = C.compare(nested, b4)
        rows.append((f"{method} ({key})", ", ".join(str(picks[k]) for k in range(C.FOLDS)), all_pick, p0[key], nested, d))
        data[method] = {"key": key, "picks": picks, "all_pick": all_pick, "current": p0[key],
                        "nested": {"HR@10": C.m4(nested[0]), "NDCG@10": C.m4(nested[1])}, "nested_minus_B4": d,
                        "every_value_all_val": {str(v): [C.m4(h), C.m4(n)] for v, (h, n) in res.items()}}
        order = sorted(res, key=lambda v: C.hr_then_ndcg(*res[v], every), reverse=True)
        tables += ["", f"## {method} ({key})", ""] + C.cv_table(
            val, [(str(v), *res[v], v == all_pick, v == p0[key]) for v in order],
            "HR@10, then NDCG@10; the formula is not trained, so this is its score on all validation questions")
        C.log(f"{method}: picks {picks}, nested HR@10 {C.m4(nested[0]):.4f}")
    # logistic regression: fitted on the other 4 folds
    X = {q["qid"]: hy.features(q, cf[q["qid"]], kg) for q in val.qs}
    y = {q["qid"]: np.array([c == val.answer[q["qid"]] for c in q["candidates"]], dtype=np.float64) for q in val.qs}
    hit, nd, coefs = np.zeros(val.n), np.zeros(val.n), {}
    for k in range(C.FOLDS):
        tr = [q for q, f in zip(val.qs, val.fold) if f != k]
        coef, intercept, ok = ht.fit_logistic(np.vstack([X[q["qid"]] for q in tr]), np.concatenate([y[q["qid"]] for q in tr]))
        coefs[k] = {"coef": [round(float(x), 4) for x in coef], "intercept": round(intercept, 4), "converged": ok}
        te = [i for i, f in enumerate(val.fold) if f == k]
        h, n = ht.per_question("logistic", [val.qs[i] for i in te], cf, kg, {**p0, "coef": coef, "intercept": intercept},
                               val.answer)
        hit[te], nd[te] = h, n
    d = C.compare((hit, nd), b4)
    rows.append(("logistic regression", "fitted on the other 4 folds", "-", "-", (hit, nd), d))
    data["logistic"] = {"fold_models": coefs, "nested": {"HR@10": C.m4(hit), "NDCG@10": C.m4(nd)}, "nested_minus_B4": d}
    dk = C.compare(kg_only, b4)
    L = ["# CF + KG formula hybrids (experiment 10): nested 5-fold cross-validation", "",
         "Each question is scored with the value chosen (or the regression fitted) on the other 4 folds of "
         "kg_match.fold_of. Differences to B4 over all 3,743 validation questions, paired bootstrap (2,000, seed 2026).", "",
         f"Check: B4 alone gives HR@10 {C.m4(b4[0]):.4f} / NDCG@10 {C.m4(b4[1]):.4f} (committed 0.716 / 0.4798).", "",
         "| method | value chosen per outer fold (0-4) | chosen on all val | committed value | HR@10 | NDCG@10 | HR@10 vs B4 [95% CI] | NDCG@10 vs B4 [95% CI] |",
         "|---|---|---|---|---|---|---|---|",
         f"| B4 alone | - | - | - | {C.m4(b4[0]):.4f} | {C.m4(b4[1]):.4f} | — | — |",
         f"| KG-only alone | - | - | - | {C.m4(kg_only[0]):.4f} | {C.m4(kg_only[1]):.4f} | {dk['HR@10_diff']:+.4f} {dk['HR@10_diff_ci95']} | "
         f"{dk['NDCG@10_diff']:+.4f} {dk['NDCG@10_diff_ci95']} |"]
    for name, picks, all_pick, cur, (h, n), d in rows:
        L.append(f"| {name} | {picks} | {all_pick} | {cur} | {C.m4(h):.4f} | {C.m4(n):.4f} | "
                 f"{d['HR@10_diff']:+.4f} {d['HR@10_diff_ci95']} | {d['NDCG@10_diff']:+.4f} {d['NDCG@10_diff_ci95']} |")
    L += tables
    o = C.out_dir(args.quick)
    C.write(os.path.join(o, "hybrid_val.md"), L, os.path.join(o, "hybrid_val.json"),
            {"B4": {"HR@10": C.m4(b4[0]), "NDCG@10": C.m4(b4[1])}, "methods": data, "environment": C.environment()})


if __name__ == "__main__":
    main()
