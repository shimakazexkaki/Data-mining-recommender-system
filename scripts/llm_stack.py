"""llm_stack: the learned CF + KG ranker plus an LLM's ranking (README experiment 15).

For each of the 100 candidates of a question:
  score = a * (ranker score) + b * (the LLM returned it) + c * (11 - its place among the LLM's 10) / 10
The ranker score comes from cf_kg_ltr_scores.py. The ranker is not retrained. The LLM ranking is a prediction file of
llm_rank.py, normally --method match --order kg --anchor: the LLM sees KG match's top 30 and returns 10. The candidates
it did not return get 0 in both LLM terms. a, b and c maximise the softmax likelihood of the answer over the 100
candidates, with an L2 penalty on b and c only, as the "combined" column of diagnose_match.py.

--split val   reads answers_val as training labels. This is the only answer file it reads.
              1. 5-fold cross-validation by kg_match.fold_of: each question is combined with weights fit on the other
                 folds. HR@10 and NDCG@10 are compared with the ranker alone on the same questions by paired bootstrap,
                 as in eval_subset.py. -> outputs/predictions/<name>_cv_val.jsonl
              2. The weights fit on every validation question that has an LLM answer -> reports/<name>_val.json
--split test  reads no answers. Applies the weights of reports/<name>_val.json -> outputs/predictions/<name>_test.jsonl.
              A question without an LLM answer keeps the ranker's ranking. The run prints how many there are.
Ties keep the ranker's order.

usage:
  python scripts/cf_kg_ltr_scores.py --split val
  python scripts/llm_stack.py --split val --llm match_kgorder_top30_anchor_Llama-3.1-8B-Instruct-fp16
  python scripts/cf_kg_ltr_scores.py --split test
  python scripts/llm_stack.py --split test --llm match_kgorder_top30_anchor_Llama-3.1-8B-Instruct-fp16
"""
import argparse
import json
import os
import sys

import numpy as np
import pyarrow.parquet as pq
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cf_kg_hybrid_tune as ht  # noqa: E402  (paired bootstrap, same as eval_subset.py)
import cf_kg_ltr_rank as lr  # noqa: E402
import cf_kg_ltr_scores as cs  # noqa: E402
import kg_match as km  # noqa: E402


def fit(X, pos):
    """softmax weights over the candidates: a starts at 1 (the ranker alone), b and c are held near 0.
    The same function as diagnose_match.fit. It is copied because methods must not import an analysis script."""
    k = np.arange(len(pos))

    def loss(w):
        s = X @ w
        s -= s.max(axis=1, keepdims=True)
        p = np.exp(s)
        z = p.sum(axis=1, keepdims=True)
        grad = np.einsum("ij,ijk->k", p / z, X) - X[k, pos].sum(axis=0)
        return np.log(z).sum() - s[k, pos].sum() + (w[1:] ** 2).sum() / 2, grad + np.r_[0.0, w[1:]]

    return minimize(loss, [1.0, 0.0, 0.0], jac=True, method="L-BFGS-B").x


def top10(cands, S):
    """the 10 best candidates by S. A stable sort keeps the ranker's order on ties."""
    return [cands[i] for i in np.argsort(-S, kind="stable")[:10]]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=".")
    ap.add_argument("--split", required=True, choices=["val", "test"])
    ap.add_argument("--features", default="clean_kg_match", choices=list(lr.FEATURE_SETS), help="the ranker version")
    ap.add_argument("--llm", required=True, help="name of the LLM prediction file: outputs/predictions/<llm>_<split>.jsonl")
    ap.add_argument("--llm-file", default=None, help="read the LLM predictions from this file instead (for checks)")
    ap.add_argument("--name", default=None, help="default: <features>_plus_<llm>")
    ap.add_argument("--out", default=None, help="folder that gets reports/ and outputs/predictions/ (default: --root)")
    args = ap.parse_args()
    R, O = args.root, args.out or args.root
    name = args.name or f"{args.features}_plus_{args.llm}"

    t = pq.read_table(cs.out_path(R, args.features, args.split)).to_pydict()
    base = {}
    for q, c, s in zip(t["qid"], t["candidate"], t["score"]):
        base.setdefault(q, ([], []))
        base[q][0].append(c)
        base[q][1].append(s)
    cand = {}                                           # the ranker's order, ties as cf_kg_ltr_rank.rank
    for q, (cs_, ss) in base.items():
        order = lr.rank({"qid": q, "candidates": cs_}, ss)
        at = {c: i for i, c in enumerate(cs_)}
        cand[q] = order
        base[q] = np.array([ss[at[c]] for c in order])
    with open(args.llm_file or f"{R}/outputs/predictions/{args.llm}_{args.split}.jsonl", encoding="utf-8") as f:
        llm = {d["qid"]: d["ranking"][:10] for d in map(json.loads, filter(str.strip, f))}
    if set(llm) - set(base):
        sys.exit(f"{len(set(llm) - set(base))} LLM questions are not in the ranker's scores")

    Q = sorted(llm) if args.split == "val" else sorted(base)
    n = {len(cand[q]) for q in Q}
    if len(n) != 1:
        sys.exit(f"questions have different numbers of candidates: {sorted(n)}")
    X = np.zeros((len(Q), n.pop(), 3))                  # ranker score, returned by the LLM, (11 - place) / 10
    for i, q in enumerate(Q):
        X[i, :, 0] = base[q]
        at = {c: j for j, c in enumerate(cand[q])}
        for p, c in enumerate(llm.get(q, [])):
            if c not in at:
                sys.exit(f"{q}: the LLM returned {c}, which is not a candidate")
            X[i, at[c], 1:] = 1.0, (10 - p) / 10

    os.makedirs(f"{O}/reports", exist_ok=True)
    os.makedirs(f"{O}/outputs/predictions", exist_ok=True)
    if args.split == "test":
        with open(f"{O}/reports/{name}_val.json", encoding="utf-8") as f:
            rep = json.load(f)
        if (rep["features"], rep["llm"]) != (args.features, args.llm):
            sys.exit(f"reports/{name}_val.json was fit for {rep['features']} + {rep['llm']}")
        w = np.array([rep["weights"][k] for k in ("a", "b", "c")])
        S = X @ w
        path = f"{O}/outputs/predictions/{name}_test.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            for i, q in enumerate(Q):
                f.write(json.dumps({"qid": q, "ranking": top10(cand[q], S[i])}) + "\n")
        print(f"{len(Q)} questions, {sum(q not in llm for q in Q)} without an LLM answer (ranker only) -> {path}")
        return

    with open(f"{R}/data/answer_key/answers_val.jsonl", encoding="utf-8") as f:
        ans = {a["qid"]: a["positive"] for a in map(json.loads, f)}
    pos = np.array([cand[q].index(ans[q]) for q in Q])
    fold = np.array([km.fold_of(q) for q in Q])
    S, fold_w = np.zeros(X.shape[:2]), []
    for v in range(km.FOLDS):
        w = fit(X[fold != v], pos[fold != v])
        S[fold == v] = X[fold == v] @ w
        fold_w.append([round(float(x), 4) for x in w])

    def hit_ndcg(at):
        return (at < 10).astype(float).tolist(), np.where(at < 10, 1 / np.log2(at + 2), 0.0).tolist()

    def place(T):                                       # where the answer lands when the candidates are sorted by T
        return (np.argsort(-T, axis=1, kind="stable") == pos[:, None]).argmax(axis=1)

    llm_at = np.array([llm[q].index(ans[q]) if ans[q] in llm[q] else 99 for q in Q])
    hs, ns = hit_ndcg(place(S))
    hb, nb = hit_ndcg(pos)
    hl, nl = hit_ndcg(llm_at)
    w = fit(X, pos)
    rep = {"name": name, "features": args.features, "llm": args.llm, "questions": len(Q),
           "questions_in_split": len(ans), "weights": dict(zip("abc", (round(float(x), 6) for x in w))),
           "fold_weights": fold_w,
           "cv": {"HR@10": ht.mean(hs), "NDCG@10": ht.mean(ns), "ranker_HR@10": ht.mean(hb),
                  "ranker_NDCG@10": ht.mean(nb), "vs_ranker": ht.paired(hs, ns, hb, nb),
                  "gained_vs_ranker": int(sum(a > b for a, b in zip(hs, hb))),
                  "lost_vs_ranker": int(sum(a < b for a, b in zip(hs, hb)))},
           "llm_alone": {"HR@10": ht.mean(hl), "NDCG@10": ht.mean(nl), "vs_ranker": ht.paired(hl, nl, hb, nb)}}
    with open(f"{O}/reports/{name}_val.json", "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=1, ensure_ascii=False)
    path = f"{O}/outputs/predictions/{name}_cv_val.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for i, q in enumerate(Q):
            f.write(json.dumps({"qid": q, "ranking": top10(cand[q], S[i])}) + "\n")
    c, d = rep["cv"], rep["cv"]["vs_ranker"]
    print(f"{name} | val, {len(Q)} of {len(ans)} questions | weights a, b, c = {w.round(4).tolist()}\n"
          f"  ranker alone HR@10 {c['ranker_HR@10']}, combined (out-of-fold) {c['HR@10']}: "
          f"{d['HR@10_diff']:+.4f} {d['HR@10_diff_ci95']}, NDCG@10 {d['NDCG@10_diff']:+.4f} {d['NDCG@10_diff_ci95']}, "
          f"gained {c['gained_vs_ranker']} / lost {c['lost_vs_ranker']}\n"
          f"  LLM alone HR@10 {rep['llm_alone']['HR@10']}\n"
          f"-> reports/{name}_val.json, {path}")
    if len(Q) < len(ans):
        print(f"WARNING: only {len(Q)} of {len(ans)} validation questions have an LLM answer. "
              "README 3.5 step 5 fits the final weights on all of them.")


if __name__ == "__main__":
    main()
