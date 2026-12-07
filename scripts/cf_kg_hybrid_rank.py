"""cf_kg_hybrid_rank: CF + KG hybrids (README experiment 10). No LLM.

Every method starts from two scores per candidate of a question:
  cf(c)  B4's score (b4_cf_rank.py with its DEFAULTS), divided by the highest B4 score in that question (0..1)
  kg(c)  the KG-only score (kg_only_rank.py): sum of the candidate's (at most 3) path scores, 0 without a path

  fusion    score = cf(c) + lam * ln(1 + kg(c))
  rrf       reciprocal rank fusion: score = 1 / (10 + rank by cf) + w / (10 + rank by kg)
  slots     keep B4's top (10 - s), add the s best KG candidates (with a path) not already in, then the rest by B4
  logistic  logistic regression on the per-candidate features in FEATURES (B4 score + path counts per edge group of
            llm_rank.EDGE_GROUPS + path scores); its weights are learned by cf_kg_hybrid_tune.py and read from
            reports/cf_kg_hybrid_tuning_val.json

Ties are broken by md5(candidate || qid), as in kg_only_rank.py and b4_cf_rank.py.
Inputs: data/inputs/user_history_2024/, users.parquet, questions_<split>.jsonl, kg_paths_<split>.parquet.
Never reads data/answer_key/ or data/analysis/ (only cf_kg_hybrid_tune.py reads the validation answers).

DEFAULTS and the logistic weights were chosen by cf_kg_hybrid_tune.py on the validation questions outside the first
1,000 (rank_data.select_questions order), so the first 1,000 are a fair check. Run --split test only once, after the
settings are final.

usage:
  python scripts/cf_kg_hybrid_rank.py --split val --method fusion --limit 1000  -> outputs/predictions/cf_kg_fusion_val.jsonl
  python scripts/cf_kg_hybrid_rank.py --split val --method logistic --limit 1000
  python scripts/cf_kg_hybrid_rank.py --split val --method rrf --w 0.3 --limit 1000 --name cf_kg_rrf03
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b4_cf_rank as b4  # noqa: E402
import rank_data as rd  # noqa: E402
from llm_rank import EDGE_GROUPS  # noqa: E402

# chosen on validation (outside the first 1,000) by cf_kg_hybrid_tune.py
DEFAULTS = dict(lam=0.02, w=0.1, rrf_k=10, slots=0)
PARAMS_FILE = "reports/cf_kg_hybrid_tuning_val.json"
FEATURES = (["cf / max cf in question", "ln(1 + cf)"]
            + [f"shown paths: {name}" for name, _, _ in EDGE_GROUPS]
            + ["kg score (sum of shown paths)", "best path score", "ln(1 + all paths found)", "has a path"])


def tie(c, qid):
    return hashlib.md5((c + qid).encode()).hexdigest()


def order_by(q, s):
    """candidates of q, best score first, ties by md5"""
    return sorted(q["candidates"], key=lambda c: (-s[c], tie(c, q["qid"])))


def load_cf(root, qs):
    """qid -> {candidate: B4 score} (b4_cf_rank.py DEFAULTS)"""
    d = b4.DEFAULTS
    X, users, artists = b4.load_matrix(root, d["weight"])
    G = b4.build_g(X, d["algo"], d["alpha"], d["beta"], d["k"])
    sc = b4.Scorer(X, users, artists)
    return {q["qid"]: sc.rank(G, q)[1] for q in qs}


def load_kg(root, split, qids):
    """(qid, candidate) -> dict(sum, max, n_all, groups) for candidates with at least one path.
    groups[i] = number of shown paths in EDGE_GROUPS[i] (first matching group wins, as in llm_rank.edge_tag)."""
    con = rd._con()
    con.execute("CREATE TABLE q (qid VARCHAR)")
    con.executemany("INSERT INTO q VALUES (?)", [(x,) for x in set(qids)])
    rows = con.execute(f"""
        SELECT p.qid, p.candidate, p.via, p.rel1, p.rel2, p.score, p.n_paths_all
        FROM read_parquet('{root}/data/inputs/kg_paths_{split}.parquet') p JOIN q USING (qid)""").fetchall()
    kg = {}
    for qid, c, via, r1, r2, s, n_all in rows:
        f = kg.setdefault((qid, c), {"sum": 0.0, "max": 0.0, "n_all": 0, "groups": [0] * len(EDGE_GROUPS)})
        f["sum"] += s
        f["max"] = max(f["max"], s)
        f["n_all"] = n_all
        for i, (_, test, _) in enumerate(EDGE_GROUPS):
            if test(via, r1, r2):
                f["groups"][i] += 1
                break
    return kg


def kg_score(kg, q):
    return {c: kg[(q["qid"], c)]["sum"] if (q["qid"], c) in kg else 0.0 for c in q["candidates"]}


def features(q, cf, kg):
    """one row of FEATURES per candidate, in q["candidates"] order"""
    m = max(cf.values()) or 1.0
    rows = []
    for c in q["candidates"]:
        f = kg.get((q["qid"], c))
        k = ([0.0] * (len(EDGE_GROUPS) + 4) if f is None else
             [*f["groups"], f["sum"], f["max"], math.log1p(f["n_all"]), 1.0])
        rows.append([cf[c] / m, math.log1p(cf[c])] + k)
    return np.array(rows, dtype=np.float64)


def rank(method, q, cf, kg, p):
    """full ordering (100 candidates) of question q. cf = {candidate: B4 score} of q, kg = load_kg(), p = settings."""
    if method == "b4":
        return order_by(q, cf)
    if method == "kg_only":
        return order_by(q, kg_score(kg, q))
    if method == "fusion":
        m = max(cf.values()) or 1.0
        ks = kg_score(kg, q)
        return order_by(q, {c: cf[c] / m + p["lam"] * math.log1p(ks[c]) for c in q["candidates"]})
    if method == "rrf":
        r1 = {c: i + 1 for i, c in enumerate(order_by(q, cf))}
        r2 = {c: i + 1 for i, c in enumerate(order_by(q, kg_score(kg, q)))}
        k = p["rrf_k"]
        return order_by(q, {c: 1 / (k + r1[c]) + p["w"] / (k + r2[c]) for c in q["candidates"]})
    if method == "slots":
        by_cf = order_by(q, cf)
        ks = kg_score(kg, q)
        top = by_cf[:10 - p["slots"]]
        extra = [c for c in order_by(q, ks) if c not in top and ks[c] > 0][:p["slots"]]
        chosen = top + extra
        return chosen + [c for c in by_cf if c not in chosen]
    if method == "logistic":
        z = features(q, cf, kg) @ np.asarray(p["coef"]) + p["intercept"]
        return order_by(q, dict(zip(q["candidates"], z.tolist())))
    raise ValueError(method)


def load_settings(root, method, overrides):
    p = dict(DEFAULTS)
    p.update({k: v for k, v in overrides.items() if v is not None})
    if method == "logistic":
        path = f"{root}/{PARAMS_FILE}"
        if not os.path.exists(path):
            sys.exit(f"--method logistic needs {PARAMS_FILE}: run python scripts/cf_kg_hybrid_tune.py first")
        with open(path, encoding="utf-8") as f:
            lg = json.load(f)["chosen"]["logistic"]
        if lg["features"] != FEATURES:
            sys.exit(f"{PARAMS_FILE} was learned with other features: rerun python scripts/cf_kg_hybrid_tune.py")
        p.update(coef=lg["coef"], intercept=lg["intercept"])
    return p


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=".")
    ap.add_argument("--split", required=True, choices=["val", "test"])
    ap.add_argument("--method", required=True, choices=["fusion", "rrf", "slots", "logistic"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--name", default=None)
    ap.add_argument("--lam", type=float, default=None, help=f"fusion weight of the KG (default {DEFAULTS['lam']})")
    ap.add_argument("--w", type=float, default=None, help=f"rrf weight of the KG ranking (default {DEFAULTS['w']})")
    ap.add_argument("--slots", type=int, default=None, help=f"slots: places kept for the KG (default {DEFAULTS['slots']})")
    args = ap.parse_args()
    R, t0 = args.root, time.time()
    p = load_settings(R, args.method, {"lam": args.lam, "w": args.w, "slots": args.slots})

    qs = rd.select_questions(rd.load_questions(R, args.split), args.limit)
    cf = load_cf(R, qs)
    kg = load_kg(R, args.split, [q["qid"] for q in qs])
    name = args.name or f"cf_kg_{args.method}"
    os.makedirs(f"{R}/outputs/predictions", exist_ok=True)
    out = f"{R}/outputs/predictions/{name}_{args.split}.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        for q in sorted(qs, key=lambda x: x["qid"]):
            f.write(json.dumps({"qid": q["qid"], "ranking": rank(args.method, q, cf[q["qid"]], kg, p)[:10]}) + "\n")
    used = {"fusion": {"lam": p["lam"]}, "rrf": {"w": p["w"], "k": p["rrf_k"]}, "slots": {"slots": p["slots"]},
            "logistic": f"weights from {PARAMS_FILE}"}[args.method]
    print(f"{len(qs)} questions -> {out} | {args.method} {used} | {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
