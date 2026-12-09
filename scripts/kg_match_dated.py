"""KG match, time-valid version: only the 6 KG match features with time stamps (README 3.7, experiment 17).

The 6 features: the 3 links (direct, through an artist, through a label; KG edges cut at the split's start) and the
3 name scripts (candidate, KG neighbours, label mates; a name exists from the artist's creation). The 10 features on
genres, area, era and type (no time stamps, README known issue 5) are left out. Everything else is kg_match.py:
the same KG, the same Listeners, the same feature code (kg_match.py is imported, never edited: cf_kg_ltr_rank.py checks
a fingerprint of its code).

Settings: those chosen on all validation by the nested cross-validation of item 5 (scripts/nested/n4_kg_match.py
--dated -> reports/nested/kg_match_dated_val.json, field all_pick_setting and the number of trees in all_pick):
the feature constants NICHE, KAPPA, LABEL_SIZE and the LightGBM settings.

  --split val   5 fold models (each trained on the other 4 folds of kg_match.fold_of) score validation out of fold
                -> reports/kg_match_dated_model_fold<k>.txt, outputs/predictions/kg_match_dated_val.jsonl
  --split test  one model trained on all 3,743 validation questions scores the test questions
                -> reports/kg_match_dated_model_final.txt, outputs/predictions/kg_match_dated_test.jsonl
                Only after README 3.7 is committed (--registered), and only once (refuses to overwrite).
Both also write data/processed/kg_match_dated_<split>.parquet: the 40 best candidates of each question with the
evidence that has time stamps only (the links text of kg_match.links_text; no own facts, no neighbourhood), and
reports/kg_match_dated_settings.json.
--check: a small run that writes nothing, to check that the script runs: 600 validation questions for training (val:
         also scored), 100 test questions scored. Test answers are never read, in any mode.

usage: python -X utf8 scripts/kg_match_dated.py --split val
       python -X utf8 scripts/kg_match_dated.py --split test --registered
then:  python -X utf8 scripts/06_evaluate.py . <split> outputs/predictions/kg_match_dated_<split>.jsonl kg_match_dated
       python -X utf8 scripts/eval_subset.py . <split> outputs/predictions/kg_match_dated_<split>.jsonl kg_match_dated
              --compare outputs/predictions/kg_only_<split>.jsonl
"""
import argparse
import json
import os
import platform
import sys
import time

import lightgbm as lgb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kg_match as km  # noqa: E402
import kg_match_tune as kt  # noqa: E402
import rank_data as rd  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))).replace("\\", "/")
DATED = ["link_direct", "link_via_artist", "link_via_label", "script_own", "script_nb", "script_lab"]
COLS = [km.FEATURES.index(f) for f in DATED]
NESTED = f"{ROOT}/reports/nested/kg_match_dated_val.json"


def model_path(which):
    return f"{ROOT}/reports/kg_match_dated_model_{which}.txt"     # which = fold0 ... fold4, final


def chosen(check=False):
    """the setting and number of trees chosen on all validation by item 5 (--check may fall back on its --quick run)"""
    path = NESTED
    if check and not os.path.exists(path):
        path = NESTED.replace("/nested/", "/nested/quick/")
    if not os.path.exists(path):
        sys.exit(f"{NESTED} is missing: run python -X utf8 scripts/nested/n4_kg_match.py --dated first")
    d = json.load(open(path, encoding="utf-8"))
    if d["features"] != DATED:
        sys.exit(f"{path} was made with other features: {d['features']}")
    if "/quick/" in path:
        print(f"check: using {path} (a --quick run)", flush=True)
    return d["all_pick_setting"], int(d["all_pick"][1])


def features(split, qs, s):
    """kg_match.features for this split with the feature constants of s; only the 6 dated columns"""
    old = km.KAPPA, km.LABEL_SIZE
    try:
        km.KAPPA, km.LABEL_SIZE = s["kappa"], (km.LABEL_SIZE[0], s["label_max"])
        kg = km.KG(ROOT, split)
        ls = km.Listeners(ROOT, kg, qs, niche=s["niche"])
        X = km.features(kg, ls)
    finally:
        km.KAPPA, km.LABEL_SIZE = old
    return kg, ls, X[:, :, COLS]


def train(X, pos, s, rounds, seed=None):
    """LightGBM LambdaRank with kg_match_tune.PARAMS and the setting s; seed: LightGBM's seed (default 2026, as
    kg_match_tune.PARAMS; scripts/seeds_test.py passes others)"""
    y = np.zeros(X.shape[:2])
    y[np.arange(len(pos)), pos] = 1
    params = dict(kt.PARAMS, num_leaves=s["num_leaves"], min_data_in_leaf=s["min_data_in_leaf"],
                  lambdarank_truncation_level=s["lambdarank_truncation_level"], monotone_constraints=[1] * X.shape[2])
    if seed is not None:
        params["seed"] = seed
    return lgb.train(params, lgb.Dataset(X.reshape(-1, X.shape[2]), y.ravel(), group=[X.shape[1]] * len(X)), rounds)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", required=True, choices=["val", "test"])
    ap.add_argument("--registered", action="store_true", help="test only: README 3.7 is committed")
    ap.add_argument("--check", action="store_true", help="small run that writes nothing")
    args = ap.parse_args()
    t0 = time.time()
    s, rounds = chosen(args.check)
    print(f"setting chosen on all validation (item 5): {s}, {rounds} trees", flush=True)
    pred = f"{ROOT}/outputs/predictions/kg_match_dated_{args.split}.jsonl"
    if args.split == "test" and not args.check:
        if not args.registered:
            sys.exit("the test is scored once, after README 3.7 (criterion) is committed: rerun with --registered")
        if os.path.exists(pred):
            sys.exit(f"{pred} exists: the test is scored once")

    # training data: validation questions, answers and features with the chosen constants
    vq = rd.load_questions(ROOT, "val")
    with open(f"{ROOT}/data/answer_key/answers_val.jsonl", encoding="utf-8") as f:
        answer = {r["qid"]: r["positive"] for r in map(json.loads, f)}
    vpos = np.array([q["candidates"].index(answer[q["qid"]]) for q in vq])
    vfold = np.array([km.fold_of(q["qid"]) for q in vq])
    if args.check:
        keep = np.arange(len(vq)) < 600
        vq, vpos, vfold = [q for q, k in zip(vq, keep) if k], vpos[keep], vfold[keep]
    vkg, vls, VX = features("val", vq, s)
    print(f"validation features {VX.shape} ({time.time() - t0:.0f} s)", flush=True)

    if args.split == "val":
        qs, kg, ls, X = vq, vkg, vls, VX
        S = np.zeros(X.shape[:2])
        for k in range(km.FOLDS):
            m = train(VX[vfold != k], vpos[vfold != k], s, rounds)
            S[vfold == k] = m.predict(X[vfold == k].reshape(-1, X.shape[2])).reshape(-1, X.shape[1])
            if not args.check:
                m.save_model(model_path(f"fold{k}"))
    else:
        qs = rd.load_questions(ROOT, "test")[:100] if args.check else rd.load_questions(ROOT, "test")
        kg, ls, X = features("test", qs, s)
        m = train(VX, vpos, s, rounds)
        if not args.check:
            m.save_model(model_path("final"))
        S = m.predict(X.reshape(-1, X.shape[2])).reshape(-1, X.shape[1])
    print(f"{len(qs)} {args.split} questions scored ({time.time() - t0:.0f} s)", flush=True)

    out = {c: [] for c in ("qid", "candidate", "rank", "score", "links")}
    rankings = []
    for k, q in enumerate(qs):
        order = km.rank_order(q, S[k])
        dense = [M[k].toarray().ravel() for M in (ls.weight, ls.plays, ls.via_artist, ls.via_label)]
        for r, j in enumerate(order[:km.N_FACTS], 1):
            out["qid"].append(q["qid"])
            out["candidate"].append(q["candidates"][j])
            out["rank"].append(r)
            out["score"].append(float(S[k, j]))
            out["links"].append(km.links_text(kg, ls, k, ls.candidates[k, j], *dense))
        rankings.append({"qid": q["qid"], "ranking": [q["candidates"][j] for j in order[:10]]})
    with_text = sum(1 for r, t in zip(out["rank"], out["links"]) if r <= 10 and t)
    print(f"top-ten items with a links text: {with_text} of {10 * len(qs)}", flush=True)
    if args.check:
        print("check: done, nothing written")
        return
    os.makedirs(f"{ROOT}/data/processed", exist_ok=True)
    os.makedirs(f"{ROOT}/outputs/predictions", exist_ok=True)
    pq.write_table(pa.table({**out, "rank": pa.array(out["rank"], pa.int16()), "score": pa.array(out["score"], pa.float32())}),
                   f"{ROOT}/data/processed/kg_match_dated_{args.split}.parquet", compression="zstd")
    with open(pred, "w", encoding="utf-8") as f:
        for r in sorted(rankings, key=lambda r: r["qid"]):
            f.write(json.dumps(r) + "\n")
    meta_path = f"{ROOT}/reports/kg_match_dated_settings.json"
    meta = json.load(open(meta_path, encoding="utf-8")) if os.path.exists(meta_path) else {}
    meta.update({"features": DATED, "setting": s, "trees": rounds, "chosen_by": "reports/nested/kg_match_dated_val.json",
                 "lightgbm": lgb.__version__, "platform": platform.platform(),
                 args.split: {"questions": len(qs), "written": time.strftime("%Y-%m-%d %H:%M"),
                              "models": [f"fold{k}" for k in range(km.FOLDS)] if args.split == "val" else ["final"]}})
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    print(f"-> {os.path.relpath(pred, ROOT)}, data/processed/kg_match_dated_{args.split}.parquet, "
          f"reports/kg_match_dated_settings.json ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
