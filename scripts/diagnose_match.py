"""diagnose_match: does an LLM ranking know anything that KG match does not? (evaluation / analysis only, validation)

KG match (kg_match.py) ranks the candidates without an LLM, and llm_rank.py --method match shows its top 30 to the LLM.
Table 1, what an LLM can be measured against that sees only the printed text of the top 30 (no order, no chances):
  random order          10 of the 30 at random
  printed numbers       a reader without any model: for each candidate the mean log of the printed (xN) in the facts, in
                        the genres and around it, plus 1 for every link
Table 2, what it costs to replace the last ones of KG match's top 10 by candidates from places 11 to 30.
Table 3, every outputs/predictions/<name>_val.jsonl against KG match on the questions of that file:
  taken from 11-30      how many candidates at KG match's places 11 to 30 the method picked, per question
  right, x random       how often such a pick is the answer, divided by the rate of a random candidate at places 11 to 30
                        (in brackets: how many picks were the answer. With 25 of them, x1.2 is not different from x1)
  won / lost            questions that only this method gets right / only KG match gets right
  combined - KG match   the method's ranking added to KG match:
                          score = a * log p(KG match) + b * (picked) + c * (11 - place among the picks) / 10
                        a, b, c are learned with 5-fold cross-validation. Difference to KG match alone with a 95% interval
                        (paired bootstrap, as in eval_subset.py). An interval above 0 means that the method knows something
                        that KG match does not, even when its own ranking is worse.
This is an analysis script: it reads data/answer_key/. Methods must never import it.

usage:
  python scripts/kg_match.py --split val
  python scripts/diagnose_match.py . [names ...]     without names: every validation file in outputs/predictions/
  -> printed tables + reports/diagnose_match_val.md
"""
import glob
import json
import os
import re
import sys

import duckdb
import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cf_kg_hybrid_tune as ht  # noqa: E402  (paired bootstrap, same as eval_subset.py)
import kg_match as km  # noqa: E402
import rank_data as rd  # noqa: E402


def printed_numbers(own, links, around):
    """the reader without a model of table 1"""
    facts, _, genres = own.partition("genres: ")
    total = links.count("; ") + 1.0 if links else 0.0
    for part in (facts, genres, around):
        total += sum(np.log(max(float(x), 0.03)) for x in re.findall(r"\(x([\d.]+)\)", part)) / (part.count(",") + 1)
    return total


def fit(X, pos):
    """weights of the softmax over the candidates (a starts at 1 = KG match alone, b and c are held near 0)"""
    k = np.arange(len(pos))

    def loss(w):
        s = X @ w
        s -= s.max(axis=1, keepdims=True)
        p = np.exp(s)
        z = p.sum(axis=1, keepdims=True)
        grad = np.einsum("ij,ijk->k", p / z, X) - X[k, pos].sum(axis=0)
        return np.log(z).sum() - s[k, pos].sum() + (w[1:] ** 2).sum() / 2, grad + np.r_[0.0, w[1:]]

    return minimize(loss, [1.0, 0.0, 0.0], jac=True, method="L-BFGS-B").x


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    R = sys.argv[1]
    files = glob.glob(f"{R}/outputs/predictions/*_val.jsonl")
    names = sys.argv[2:] or sorted({os.path.basename(x)[:-len("_val.jsonl")] for x in files} - {"kg_match"})
    with open(f"{R}/data/answer_key/answers_val.jsonl", encoding="utf-8") as f:
        ans = {a["qid"]: a["positive"] for a in map(json.loads, f)}
    cand, p, text = {}, {}, {}                          # in KG match's order
    for q, c, x, *t in duckdb.sql(f"""SELECT qid, candidate, p, own, links, around
                                      FROM read_parquet('{R}/data/processed/kg_match_val.parquet') ORDER BY qid, rank""").fetchall():
        cand.setdefault(q, []).append(c)
        p.setdefault(q, []).append(x)
        text.setdefault(q, []).append(t)
    place = {q: cand[q].index(ans[q]) for q in cand}    # 0 = KG match's first candidate is the answer

    def reader_place(q):                                # ties: expected place among the equals
        if place[q] >= 30:
            return 99
        s = np.array([printed_numbers(*t) for t in text[q][:30]])
        return (s > s[place[q]]).sum() + ((s == s[place[q]]).sum() - 1) / 2

    first = [q["qid"] for q in rd.select_questions(rd.load_questions(R, "val"), 1000)]
    r, r1 = np.array([place[q] for q in cand]), np.array([place[q] for q in first])
    reader = {q: reader_place(q) for q in cand}
    lines = [f"| sees only the printed text of the top 30 | HR@10, all {len(r):,} questions | HR@10, first 1,000 |", "|---|---|---|",
             f"| random order | {np.mean(r < 30) / 3:.3f} | {np.mean(r1 < 30) / 3:.3f} |",
             f"| adds up the printed numbers, no model | {np.mean([x < 10 for x in reader.values()]):.3f} | "
             f"{np.mean([reader[q] < 10 for q in first]):.3f} |",
             f"| KG match itself | {np.mean(r < 10):.3f} | {np.mean(r1 < 10):.3f} |",
             f"| best possible: the answer is in the top 30 | {np.mean(r < 30):.3f} | {np.mean(r1 < 30):.3f} |", ""]

    below = np.mean((r >= 10) & (r < 30))
    lines += [f"| replaced (all {len(r):,} questions) | the answer is one of them | random candidates from 11-30 find | the new ones "
              "must be better than random by |", "|---|---|---|---|"]
    for k in (1, 2, 3):
        lost, found = np.mean((r >= 10 - k) & (r < 10)), below * k / 20
        lines.append(f"| the last {k} of the top 10 | {lost:.1%} | {found:.1%} | x{lost / found:.1f} |")
    lines += ["", "| method | questions | HR@10 | KG match HR@10 | taken from 11-30 | right, x random | won / lost | "
              "combined - KG match, HR@10 | combined - KG match, NDCG@10 |", "|---|---|---|---|---|---|---|---|---|"]
    for name in names:
        path = f"{R}/outputs/predictions/{name}_val.jsonl"
        if not os.path.exists(path):
            print(f"skip {name}: {path} not found")
            continue
        with open(path, encoding="utf-8") as f:
            pred = {d["qid"]: d["ranking"][:10] for d in map(json.loads, filter(str.strip, f))}
        Q = sorted(pred)
        k, pos, fold = np.arange(len(Q)), np.array([place[q] for q in Q]), np.array([km.fold_of(q) for q in Q])
        X = np.zeros((len(Q), 100, 3))                  # log p(KG match), picked, (11 - place among the picks) / 10
        X[:, :, 0] = np.log(np.maximum([p[q] for q in Q], 1e-12))
        for i, q in enumerate(Q):
            for at, c in enumerate(pred[q]):
                X[i, cand[q].index(c), 1:] = 1.0, (10 - at) / 10
        both = np.zeros(X.shape[:2])
        for v in range(km.FOLDS):
            both[fold == v] = X[fold == v] @ fit(X[fold != v], pos[fold != v])

        def hit_ndcg(S):                                # ties keep KG match's order
            at = (np.argsort(-S, axis=1, kind="stable") == pos[:, None]).argmax(axis=1)
            return (at < 10).astype(float).tolist(), np.where(at < 10, 1 / np.log2(at + 2), 0.0).tolist()

        d = ht.paired(*hit_ndcg(both), *hit_ndcg(X[:, :, 0]))
        hit, kg_hit = X[k, pos, 1] > 0, pos < 10
        taken, right = X[:, 10:30, 1].sum(), hit[(pos >= 10) & (pos < 30)].sum()
        rate = np.mean((pos >= 10) & (pos < 30)) / 20
        lines.append(f"| {name} | {len(Q)} | {hit.mean():.3f} | {kg_hit.mean():.3f} | {taken / len(Q):.2f} | "
                     f"x{right / max(taken, 1) / rate:.1f} ({right}) | {(hit & ~kg_hit).sum()} / {(kg_hit & ~hit).sum()} | "
                     + " | ".join(f"{d[m + '_diff']:+.3f} [{d[m + '_diff_ci95'][0]:+.3f}, {d[m + '_diff_ci95'][1]:+.3f}]"
                                  for m in ("HR@10", "NDCG@10")) + " |")
    print("\n".join(lines))
    os.makedirs(f"{R}/reports", exist_ok=True)
    with open(f"{R}/reports/diagnose_match_val.md", "w", encoding="utf-8") as f:
        f.write("# KG match against other rankings (validation)\n\n" + "\n".join(lines) + "\n\nThe columns are explained in "
                "scripts/diagnose_match.py.\n")


if __name__ == "__main__":
    main()
