"""cf_kg_ltr_scores: the learned CF + KG ranker's score for all 100 candidates of every question (README experiment 15).

cf_kg_ltr_tune.py and cf_kg_ltr_rank.py keep only the top 10. llm_stack.py adds an LLM ranking to the ranker's scores,
so it needs every candidate's score:
  --split val   out-of-fold, computed exactly as cf_kg_ltr_tune.py does (same folds, seeds and settings): each question
                is scored by a model that never saw its answer. Reads answers_val as training labels and never test.
                Writes no model file. Stops unless the top 10 equals the committed
                outputs/predictions/cf_kg_ltr_<features>_cv_val.jsonl for every question.
  --split test  the committed final model with the checks of cf_kg_ltr_rank.py. Reads no answers. If
                outputs/predictions/cf_kg_ltr_<features>_test.jsonl exists, the top 10 must equal it.
Output: outputs/scores/cf_kg_ltr_<features>_<cv_val | test>.parquet   qid, candidate, score
        Higher is better. Ties are broken as in cf_kg_ltr_rank.rank (md5).

usage:
  python scripts/cf_kg_ltr_scores.py --split val      # about 3 minutes on a laptop CPU
  python scripts/cf_kg_ltr_scores.py --split test
"""
import argparse
import json
import os
import random
import sys
import time

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cf_kg_ltr_rank as lr  # noqa: E402
import rank_data as rd  # noqa: E402


def out_path(R, features, split):
    return f"{R}/outputs/scores/cf_kg_ltr_{features}_{'cv_val' if split == 'val' else 'test'}.parquet"


def oof_scores(R, features, qs, ctx):
    """cf_kg_ltr_tune.main's crossval() for one feature set"""
    import numpy as np
    import cf_kg_ltr_tune as tune
    with open(f"{R}/data/answer_key/answers_val.jsonl", encoding="utf-8") as f:
        ans = {a["qid"]: a["positive"] for a in map(json.loads, f)}
    rows = {q["qid"]: ctx.rows(q) for q in qs}
    init = {q["qid"]: ctx.init_score(q) for q in qs}
    label = {q["qid"]: np.array([1.0 if c == ans[q["qid"]] else 0.0 for c in q["candidates"]]) for q in qs}
    shuffled = list(qs)
    random.Random(tune.FOLD_SEED).shuffle(shuffled)
    folds = [shuffled[i::tune.FOLDS] for i in range(tune.FOLDS)]
    cols, _ = lr.columns(features)
    oof = {}
    for k in range(tune.FOLDS):
        model = tune.train([q for j in range(tune.FOLDS) if j != k for q in folds[j]], cols, rows, init, label)
        oof.update(tune.scores(model, folds[k], cols, rows, init))
    return oof


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=".")
    ap.add_argument("--split", required=True, choices=["val", "test"])
    ap.add_argument("--features", default="clean_kg_match", choices=list(lr.FEATURE_SETS))
    args = ap.parse_args()
    R, t0 = args.root, time.time()
    qs = rd.load_questions(R, args.split)   # cf_kg_ltr_tune.py uses this order for its folds
    ctx = lr.Context(R, args.split, qs)
    if args.split == "val":
        sc = oof_scores(R, args.features, qs, ctx)
        check = f"{R}/outputs/predictions/cf_kg_ltr_{args.features}_cv_val.jsonl"
    else:
        model = lr.load_model(R, args.features)
        cols, _ = lr.columns(args.features)
        sc = {q["qid"]: model.predict(ctx.rows(q)[:, cols]) + ctx.init_score(q) for q in qs}
        check = f"{R}/outputs/predictions/cf_kg_ltr_{args.features}_test.jsonl"

    if os.path.exists(check):
        with open(check, encoding="utf-8") as f:
            top = {d["qid"]: d["ranking"] for d in map(json.loads, f)}
        differ = [q["qid"] for q in qs if lr.rank(q, sc[q["qid"]])[:10] != top.get(q["qid"])]
        if differ:
            sys.exit(f"the top 10 differs from {check} for {len(differ)} questions (first: {differ[0]}): nothing written")
        print(f"top 10 equals {check} for all {len(qs)} questions")
    elif args.split == "val":
        sys.exit(f"{check} is missing: it is committed, restore it with git checkout")

    out = out_path(R, args.features, args.split)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    pq.write_table(pa.table({"qid": [q["qid"] for q in qs for _ in q["candidates"]],
                             "candidate": [c for q in qs for c in q["candidates"]],
                             "score": [float(s) for q in qs for s in sc[q["qid"]]]}), out)
    print(f"{len(qs)} questions -> {out} | {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
