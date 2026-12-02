"""b4_tune_on_validation: choose B4's settings on the validation split (like kg06 does for the KG thresholds).

Tries every setting in the grid below with the ranking code of b4_cf_rank.py on all validation questions and scores
each with the validation answers. This is the only B4 script that reads data/answer_key/, and only answers_val.
The test split is never touched; run b4_cf_rank.py --split test once with the chosen settings.

  itemknn: weight {binary, log} x alpha {0, 0.5, 1, 1.5, 2} x beta {0, 0.5, 1, 1.5, 2}
  userknn: weight {binary, log} x k {20, 50, 100, 200, 500, all}

Writes reports/b4_tuning_val.json and .md and prints the best setting (by HR@10, then NDCG@10). If it differs from
DEFAULTS in b4_cf_rank.py, update DEFAULTS there.
usage: python scripts/b4_tune_on_validation.py [root]
"""
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b4_cf_rank as b4  # noqa: E402
import rank_data as rd  # noqa: E402


def score(sc, G, qs, answers):
    hit = nd = 0.0
    for q in qs:
        ranking, _ = sc.rank(G, q)
        a = answers[q["qid"]]
        if a in ranking:
            hit += 1
            nd += 1 / math.log2(ranking.index(a) + 2)
    return round(hit / len(qs), 4), round(nd / len(qs), 4)


def main():
    R = sys.argv[1] if len(sys.argv) > 1 else "."
    qs = rd.load_questions(R, "val")
    answers = {}
    with open(f"{R}/data/answer_key/answers_val.jsonl", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                answers[r["qid"]] = r["positive"]
    rows, t0 = [], time.time()
    for weight in ("binary", "log"):
        X, users, artists = b4.load_matrix(R, weight)
        sc = b4.Scorer(X, users, artists)
        for alpha in (0.0, 0.5, 1.0, 1.5, 2.0):
            M = b4.gram(X, alpha)
            for beta in (0.0, 0.5, 1.0, 1.5, 2.0):
                hr, ndcg = score(sc, b4.g_itemknn(M, X, beta), qs, answers)
                rows.append(dict(algo="itemknn", weight=weight, alpha=alpha, beta=beta, k=None, HR10=hr, NDCG10=ndcg))
                print(rows[-1], f"{time.time() - t0:.0f} s", flush=True)
            if alpha == 0.0:
                for k in (20, 50, 100, 200, 500, 0):
                    hr, ndcg = score(sc, b4.g_userknn(M, X, k), qs, answers)
                    rows.append(dict(algo="userknn", weight=weight, alpha=None, beta=None, k=k or "all",
                                     HR10=hr, NDCG10=ndcg))
                    print(rows[-1], f"{time.time() - t0:.0f} s", flush=True)
    best = max(rows, key=lambda r: (r["HR10"], r["NDCG10"]))
    os.makedirs(f"{R}/reports", exist_ok=True)
    with open(f"{R}/reports/b4_tuning_val.json", "w", encoding="utf-8") as f:
        json.dump({"questions": len(qs), "best": best, "grid": rows}, f, indent=1)
    with open(f"{R}/reports/b4_tuning_val.md", "w", encoding="utf-8") as f:
        f.write(f"# B4 tuning on validation ({len(qs)} questions)\n\n"
                "| algo | weight | alpha | beta | k | HR@10 | NDCG@10 |\n|---|---|---|---|---|---|---|\n")
        for r in sorted(rows, key=lambda r: (-r["HR10"], -r["NDCG10"])):
            f.write("| " + " | ".join("" if r[c] is None else str(r[c]) for c in
                                      ("algo", "weight", "alpha", "beta", "k", "HR10", "NDCG10")) + " |\n")
    print("best:", best)


if __name__ == "__main__":
    main()
