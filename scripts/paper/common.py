"""Shared code of the paper analyses in scripts/paper/ (see scripts/paper/README.md).

These are evaluation scripts. They read data/answer_key/ to describe frozen methods, so no method may import them.
The bootstrap is the one of scripts/eval_subset.py (2,000 resamples of questions, random.Random(2026)), so intervals
computed here match the ones in reports/. Results go to reports/paper/. Intermediate results that take minutes to
rebuild go to work/paper_cache/, which git ignores.
"""
import json
import math
import os
import random
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
OUT = os.path.join(ROOT, "reports", "paper")
CACHE = os.path.join(ROOT, "work", "paper_cache")

PRED = {  # paper name -> prediction file stem (split appended)
    "KG-only": "kg_only",
    "KG match": "kg_match",
    "B4": "b4",
    "CF+KG": "cf_kg_ltr_clean_kg_match",
    "CF+KG no undated": "cf_kg_ltr_clean_kg_match_no_undated",
    "clean": "cf_kg_ltr_clean",
}


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def questions(split):
    return {q["qid"]: q for q in read_jsonl(f"{ROOT}/data/inputs/questions_{split}.jsonl")}


def answers(split):
    return {a["qid"]: a for a in read_jsonl(f"{ROOT}/data/answer_key/answers_{split}.jsonl")}


def predictions(stem, split):
    """Top-10 lists of a committed prediction file. On validation the learned rankers use their cross-validated files."""
    name = f"{stem}_cv_val" if split == "val" and stem.startswith("cf_kg_ltr_") else f"{stem}_{split}"
    return {p["qid"]: p["ranking"][:10] for p in read_jsonl(f"{ROOT}/outputs/predictions/{name}.jsonl")}


def hits(pred, ans, qids):
    return [1.0 if ans[q]["positive"] in pred.get(q, []) else 0.0 for q in qids]


def ndcg(pred, ans, qids):
    out = []
    for q in qids:
        r = pred.get(q, [])
        a = ans[q]["positive"]
        out.append(1 / math.log2(r.index(a) + 2) if a in r else 0.0)
    return out


def paired_ci(x, y, resamples=2000, seed=2026):
    """Mean of x - y and its 95% percentile interval, exactly as eval_subset.py."""
    d = [a - b for a, b in zip(x, y)]
    m = len(d)
    if m == 0:
        return float("nan"), (float("nan"), float("nan"))
    rng = random.Random(seed)
    boot = []
    for _ in range(resamples):
        idx = [rng.randrange(m) for _ in range(m)]
        boot.append(sum(d[i] for i in idx) / m)
    boot.sort()
    lo, hi = int(0.025 * resamples), int(0.975 * resamples) - 1
    return sum(d) / m, (boot[lo], boot[hi])


def fmt_ci(mean, ci, digits=3):
    f = f"{{:+.{digits}f}}"
    return f"{f.format(mean)} [{f.format(ci[0])}, {f.format(ci[1])}]"


def write(name, text):
    """Print a result and save it as reports/paper/<name>."""
    print(text)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name), "w", encoding="utf-8") as f:
        f.write(text + "\n")


def b4_ranks(split, qs):
    """B4's rank of every candidate, 1 = best, with the committed settings of scripts/b4_cf_rank.py.

    Cached in work/paper_cache/. Its top ten must equal the committed outputs/predictions/b4_<split>.jsonl.
    """
    path = os.path.join(CACHE, f"b4_ranks_{split}.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            ranks = json.load(f)
    else:
        import b4_cf_rank as b4
        d = b4.DEFAULTS
        X, users, artists = b4.load_matrix(ROOT, d["weight"])
        G = b4.build_g(X, d["algo"], d["alpha"], d["beta"], d["k"])
        sc = b4.Scorer(X, users, artists)
        ranks = {}
        for qid, q in qs.items():
            order, _ = sc.rank(G, q, k=100)
            ranks[qid] = {c: i + 1 for i, c in enumerate(order)}
        os.makedirs(CACHE, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(ranks, f)
    top = predictions("b4", split)
    assert all(ranks[q][c] == i + 1 for q in qs for i, c in enumerate(top[q])), \
        f"B4's ranks differ from outputs/predictions/b4_{split}.jsonl. Delete {path} and rerun."
    return ranks


def oof_scores(features):
    """Every validation candidate's out-of-fold score from the CF+KG ranker of a feature set: {(qid, candidate): score}.

    Same folds, seeds and settings as scripts/cf_kg_ltr_tune.py, so each question is scored by a model that never saw
    its answer. Trains 5 models (a few minutes on a laptop CPU) and writes no model file. Cached in work/paper_cache/.
    The top ten must equal the committed outputs/predictions/cf_kg_ltr_<features>_cv_val.jsonl.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq
    path = os.path.join(CACHE, f"cf_kg_ltr_{features}_oof_val.parquet")
    if not os.path.exists(path):
        import numpy as np

        import cf_kg_ltr_rank as lr
        import cf_kg_ltr_tune as tune
        import rank_data as rd
        qs = rd.load_questions(ROOT, "val")   # cf_kg_ltr_tune.py builds its folds in this order
        ctx = lr.Context(ROOT, "val", qs)
        ans = answers("val")
        rows = {q["qid"]: ctx.rows(q) for q in qs}
        init = {q["qid"]: ctx.init_score(q) for q in qs}
        label = {q["qid"]: np.array([1.0 if c == ans[q["qid"]]["positive"] else 0.0 for c in q["candidates"]]) for q in qs}
        shuffled = list(qs)
        random.Random(tune.FOLD_SEED).shuffle(shuffled)
        folds = [shuffled[i::tune.FOLDS] for i in range(tune.FOLDS)]
        cols, _ = lr.columns(features)
        sc = {}
        for k in range(tune.FOLDS):
            model = tune.train([q for j in range(tune.FOLDS) if j != k for q in folds[j]], cols, rows, init, label)
            sc.update(tune.scores(model, folds[k], cols, rows, init))
        top = predictions(f"cf_kg_ltr_{features}", "val")
        differ = [q["qid"] for q in qs if lr.rank(q, sc[q["qid"]])[:10] != top[q["qid"]]]
        assert not differ, f"{features}: the top ten differs from the committed _cv_val file for {len(differ)} questions"
        os.makedirs(CACHE, exist_ok=True)
        pq.write_table(pa.table({"qid": [q["qid"] for q in qs for _ in q["candidates"]],
                                 "candidate": [c for q in qs for c in q["candidates"]],
                                 "score": [float(s) for q in qs for s in sc[q["qid"]]]}), path)
    t = pq.read_table(path).to_pydict()
    return dict(zip(zip(t["qid"], t["candidate"]), t["score"]))
