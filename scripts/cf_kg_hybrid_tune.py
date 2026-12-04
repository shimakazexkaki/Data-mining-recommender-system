"""cf_kg_hybrid_tune: choose the CF + KG hybrid settings on validation and check them (README experiment 10).

The validation questions are split with rank_data.select_questions (the order llm_rank.py --limit uses):
  first 1,000      only used to check the chosen settings (the same 1,000 every LLM version was run on)
  other 2,743      used to choose lam (fusion), w (rrf), s (slots) and to fit the logistic regression

Uses the ranking code of cf_kg_hybrid_rank.py. This is the only hybrid script that reads data/answer_key/, and only
answers_val. The test split is never touched.

Writes reports/cf_kg_hybrid_tuning_val.json (chosen settings + logistic weights, read by cf_kg_hybrid_rank.py) and
reports/cf_kg_hybrid_tuning_val.md:
  - every setting tried, scored on the 2,743
  - each method with its chosen setting on the first 1,000, with the paired difference to B4 and a 95% bootstrap
    interval (2,000 resamples, seed 2026, as eval_subset.py)
  - HR@10 by the answer's number of 2024 listeners (first 1,000)
  - how often B4's picks can be explained by a KG path
If a chosen value differs from DEFAULTS in cf_kg_hybrid_rank.py, update DEFAULTS there.
usage: python scripts/cf_kg_hybrid_tune.py [root]
"""
import json
import math
import os
import random
import sys
import time

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cf_kg_hybrid_rank as hy  # noqa: E402
import rank_data as rd  # noqa: E402

GRID = {"fusion": ("lam", [0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0]),
        "rrf": ("w", [0, 0.1, 0.2, 0.3, 0.5, 1.0]),
        "slots": ("slots", [0, 1, 2, 3])}
SLICES = [(3, 5), (6, 9), (10, 14), (15, 22)]


def per_question(method, Q, cf, kg, p, ans):
    hit, nd = [], []
    for q in Q:
        top = hy.rank(method, q, cf[q["qid"]], kg, p)[:10]
        a = ans[q["qid"]]
        hit.append(1.0 if a in top else 0.0)
        nd.append(1 / math.log2(top.index(a) + 2) if a in top else 0.0)
    return hit, nd


def mean(x):
    return round(sum(x) / len(x), 4) if x else None


def paired(h1, n1, h2, n2, resamples=2000):
    """same bootstrap as eval_subset.py: this minus other, 95% interval over questions"""
    dh = [a - b for a, b in zip(h1, h2)]
    dn = [a - b for a, b in zip(n1, n2)]
    rng, m = random.Random(2026), len(dh)
    bh, bn = [], []
    for _ in range(resamples):
        idx = [rng.randrange(m) for _ in range(m)]
        bh.append(sum(dh[i] for i in idx) / m)
        bn.append(sum(dn[i] for i in idx) / m)
    bh.sort()
    bn.sort()
    lo, hi = int(0.025 * resamples), int(0.975 * resamples) - 1
    return {"HR@10_diff": mean(dh), "HR@10_diff_ci95": [round(bh[lo], 4), round(bh[hi], 4)],
            "NDCG@10_diff": mean(dn), "NDCG@10_diff_ci95": [round(bn[lo], 4), round(bn[hi], 4)]}


def fit_logistic(X, y, C=1.0):
    """L2-regularised logistic regression (same objective as scikit-learn's default: 0.5|w|^2 + C * log-loss,
    intercept not penalised), fitted with L-BFGS."""
    ys = 2.0 * y - 1.0

    def f(wb):
        w, b = wb[:-1], wb[-1]
        m = -ys * (X @ w + b)
        g = C * (-ys * expit(m))
        return 0.5 * w @ w + C * np.logaddexp(0, m).sum(), np.concatenate([w + X.T @ g, [g.sum()]])

    res = minimize(f, np.zeros(X.shape[1] + 1), jac=True, method="L-BFGS-B", options={"maxiter": 5000})
    return res.x[:-1], float(res.x[-1]), bool(res.success)


def main():
    R = sys.argv[1] if len(sys.argv) > 1 else "."
    t0 = time.time()
    allq = rd.load_questions(R, "val")
    first = {q["qid"] for q in rd.select_questions(allq, 1000)}
    D = [q for q in allq if q["qid"] in first]       # first 1,000: check
    A = [q for q in allq if q["qid"] not in first]   # other 2,743: choose
    ans, listeners = {}, {}
    with open(f"{R}/data/answer_key/answers_val.jsonl", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                ans[r["qid"]], listeners[r["qid"]] = r["positive"], r["pos_listeners"]
    cf = hy.load_cf(R, allq)
    kg = hy.load_kg(R, "val", [q["qid"] for q in allq])
    print(f"loaded B4 scores and KG paths for {len(allq)} questions ({time.time() - t0:.0f} s)", flush=True)

    p = dict(hy.DEFAULTS)
    grid_rows = []
    for method, (key, values) in GRID.items():
        best = None
        for v in values:
            h, n = per_question(method, A, cf, kg, {**p, key: v}, ans)
            grid_rows.append({"method": method, key: v, "HR@10": mean(h), "NDCG@10": mean(n)})
            if best is None or (mean(h), mean(n)) > best[0]:
                best = ((mean(h), mean(n)), v)
        p[key] = best[1]
        print(f"{method}: {key} = {best[1]} (other 2,743: HR@10 {best[0][0]}, NDCG@10 {best[0][1]})", flush=True)

    Xtr = np.vstack([hy.features(q, cf[q["qid"]], kg) for q in A])
    ytr = np.array([c == ans[q["qid"]] for q in A for c in q["candidates"]], dtype=np.float64)
    coef, intercept, ok = fit_logistic(Xtr, ytr)
    p.update(coef=coef.tolist(), intercept=intercept)
    print(f"logistic: fitted on {len(ytr):,} candidates (converged: {ok})", flush=True)

    methods = [("b4", "B4 alone"), ("kg_only", "KG-only alone"),
               ("fusion", f"fusion (lam={p['lam']})"), ("rrf", f"rrf (w={p['w']}, k={p['rrf_k']})"),
               ("slots", f"slots (KG slots={p['slots']})"), ("logistic", "logistic regression")]
    res, pq = [], {}
    for m, label in methods:
        pq[m] = per_question(m, D, cf, kg, p, ans)
        ha, na = per_question(m, A, cf, kg, p, ans)
        row = {"method": m, "label": label, "other_2743": {"HR@10": mean(ha), "NDCG@10": mean(na)},
               "first_1000": {"HR@10": mean(pq[m][0]), "NDCG@10": mean(pq[m][1])}}
        if m != "b4":
            row["first_1000"]["vs_B4"] = paired(*pq[m], *pq["b4"])
        res.append(row)
        print(label, row["first_1000"], flush=True)

    slices = []
    for lo, hi in SLICES:
        idx = [i for i, q in enumerate(D) if lo <= listeners[q["qid"]] <= hi]
        slices.append({"answer_listeners": f"{lo}-{hi}", "questions": len(idx),
                       **{m: mean([pq[m][0][i] for i in idx]) for m, _ in methods}})

    b4_top = {q["qid"]: hy.rank("b4", q, cf[q["qid"]], kg, p)[:10] for q in allq}
    cover = {}
    for part, Q in (("first_1000", D), ("all_val", allq)):
        hits = [q for q in Q if ans[q["qid"]] in b4_top[q["qid"]]]
        cover[part] = {
            "B4_top10_with_a_path": round(float(np.mean([sum((q["qid"], c) in kg for c in b4_top[q["qid"]]) / 10
                                                         for q in Q])), 4),
            "B4_hits_whose_answer_has_a_path": round(float(np.mean([(q["qid"], ans[q["qid"]]) in kg for q in hits])), 4),
            "B4_hits": len(hits), "questions": len(Q)}

    chosen = {"fusion": {"lam": p["lam"]}, "rrf": {"w": p["w"], "k": p["rrf_k"]}, "slots": {"slots": p["slots"]},
              "logistic": {"features": hy.FEATURES, "coef": p["coef"], "intercept": p["intercept"], "C": 1.0,
                           "converged": ok}}
    os.makedirs(f"{R}/reports", exist_ok=True)
    with open(f"{R}/{hy.PARAMS_FILE}", "w", encoding="utf-8") as f:
        json.dump({"choose_on": f"validation questions outside the first 1,000 ({len(A)})",
                   "check_on": f"first 1,000 validation questions ({len(D)})", "chosen": chosen,
                   "results": res, "slices_first_1000": slices, "explanation_coverage": cover, "grid": grid_rows},
                  f, indent=1, ensure_ascii=False)

    md = ["# CF + KG hybrids on validation\n",
          f"Settings chosen on the {len(A):,} validation questions outside the first 1,000; checked on the first "
          f"{len(D):,} (the subset every LLM version was run on). Written by `scripts/cf_kg_hybrid_tune.py`.\n",
          "## Chosen settings on the first 1,000\n",
          "| method | HR@10 | NDCG@10 | HR@10 vs B4 [95% CI] | NDCG@10 vs B4 [95% CI] | HR@10 on the other 2,743 |",
          "|---|---|---|---|---|---|"]
    for r in res:
        d = r["first_1000"]
        v = d.get("vs_B4")
        md.append(f"| {r['label']} | {d['HR@10']} | {d['NDCG@10']} | "
                  + (f"{v['HR@10_diff']:+.4f} {v['HR@10_diff_ci95']} | {v['NDCG@10_diff']:+.4f} {v['NDCG@10_diff_ci95']}"
                     if v else "— | —") + f" | {r['other_2743']['HR@10']} |")
    md += ["\n## HR@10 by the answer's number of 2024 listeners (first 1,000)\n",
           "| listeners | questions | " + " | ".join(l for _, l in methods) + " |",
           "|---|---|" + "---|" * len(methods)]
    for s in slices:
        md.append(f"| {s['answer_listeners']} | {s['questions']} | " + " | ".join(str(s[m]) for m, _ in methods) + " |")
    md += ["\n## Can the KG explain B4's picks?\n", "| questions | B4 top-10 with a KG path | B4 hits whose answer has a KG path |",
           "|---|---|---|"]
    for part, c in cover.items():
        md.append(f"| {part} ({c['questions']}) | {c['B4_top10_with_a_path']:.1%} | "
                  f"{c['B4_hits_whose_answer_has_a_path']:.1%} of {c['B4_hits']} |")
    md += ["\n## Logistic regression weights (features are not standardised)\n", "| feature | weight |", "|---|---|"]
    md += [f"| {n} | {w:+.4f} |" for n, w in zip(hy.FEATURES, p["coef"])] + [f"| intercept | {p['intercept']:+.4f} |"]
    md += ["\n## Every setting tried (other 2,743)\n", "| method | setting | HR@10 | NDCG@10 |", "|---|---|---|---|"]
    for g in grid_rows:
        key = GRID[g["method"]][0]
        md.append(f"| {g['method']} | {key}={g[key]} | {g['HR@10']} | {g['NDCG@10']} |")
    with open(f"{R}/reports/cf_kg_hybrid_tuning_val.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print(f"-> {hy.PARAMS_FILE} and reports/cf_kg_hybrid_tuning_val.md ({time.time() - t0:.0f} s)")
    if any(p[k] != hy.DEFAULTS[k] for k in ("lam", "w", "slots")):
        print("NOTE: the chosen values differ from DEFAULTS in cf_kg_hybrid_rank.py; update DEFAULTS there.")


if __name__ == "__main__":
    main()
