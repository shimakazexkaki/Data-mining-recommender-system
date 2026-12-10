"""seeds_test: the test results of every learned method with 6 seeds (README 3.8, experiment 18). TransE is not here.

Seeds 2026 and 1-5, the same 6 as the validation stability check of experiment 12. Seed 2026 is the registered main
result of each method and is not recomputed: its committed test predictions are used. Seeds 1-5 train new final models
with every random choice of the training changed together (LightGBM's seed, from which it draws its bagging and
feature-fraction seeds; for CF+KG also the shuffle that picks the 20% early-stopping questions). Everything else is the
frozen method: the same features, settings, number of trees (KG match) and training questions (all 3,743 validation
questions).

  method                 trained like                             seed 2026 (registered) from
  KG match               kg_match_tune.py, final model, 500 trees outputs/predictions/kg_match_test.jsonl
  KG match time-valid    kg_match_dated.py --split test           outputs/predictions/kg_match_dated_test.jsonl (README 3.7)
  CF+KG, 4 versions      cf_kg_ltr_tune.py, final model           outputs/predictions/cf_kg_ltr_<version>_test.jsonl
  Random                 md5(candidate + qid + "random" + seed)   outputs/predictions/random_test.jsonl
MostPop, KG-only and B4 have no random part: one result each, reused in every comparison.

Comparisons (paired bootstrap of eval_subset.py, 2,000 resamples, seed 2026; this seed of each learned method against
the same seed of the other when both have seeds):
  KG match vs KG-only, KG match time-valid vs KG-only, each CF+KG version vs B4,
  CF+KG time-valid (clean_kg_match_no_undated) vs clean, clean_kg_match vs clean_kg_match_no_undated.
For each: the 6 results, mean +- sd (ddof 1), min - max, and how many of the 6 have a 95% interval entirely above 0.

Check: seed 2026 is also retrained here (not used) and compared with the committed predictions: on the machine that
trained the committed models the top tens should be identical (another machine may grow other trees, README exp. 12).

  --registered   required for the test run: README 3.8 is committed; refuses if reports/seeds_test.json exists
  --check        small run that writes nothing and reads no test answers: 600 validation questions for training,
                 100 test questions scored, every method and seed
usage: python -X utf8 scripts/seeds_test.py --registered     (about 15-30 min)
writes: outputs/predictions/seeds/<method>_s<seed>_test.jsonl (seeds 1-5), reports/seeds_test.md and .json
"""
import argparse
import hashlib
import json
import math
import os
import platform
import random
import sys
import time

import lightgbm as lgb
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cf_kg_hybrid_tune as ht  # noqa: E402  (paired bootstrap of eval_subset.py)
import cf_kg_ltr_rank as lr  # noqa: E402
import cf_kg_ltr_tune as lt  # noqa: E402
import kg_match as km  # noqa: E402
import kg_match_dated as kd  # noqa: E402
import kg_match_tune as kt  # noqa: E402
import rank_data as rd  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))).replace("\\", "/")
SEEDS = [2026, 1, 2, 3, 4, 5]
NEW = SEEDS[1:]
VERSIONS = ["clean_kg_match_no_undated", "clean_kg_match", "clean", "full"]
KGM_ROUNDS = 500                       # reports/kg_match_tuning_val.json, the committed final model
PRED = f"{ROOT}/outputs/predictions"
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.0f} s]", *a, flush=True)


def committed(name):
    path = f"{PRED}/{name}_test.jsonl"
    if not os.path.exists(path):
        sys.exit(f"{path} is missing (the registered seed-2026 run of {name})")
    with open(path, encoding="utf-8") as f:
        return {r["qid"]: r["ranking"] for r in map(json.loads, f)}


def top10(q, s):
    return [q["candidates"][j] for j in km.rank_order(q, s)[:10]]


# ---------------------------------------------------------------- training data (validation) and test features
def val_data(check):
    qs = rd.load_questions(ROOT, "val")
    with open(f"{ROOT}/data/answer_key/answers_val.jsonl", encoding="utf-8") as f:
        answer = {r["qid"]: r["positive"] for r in map(json.loads, f)}
    pos = np.array([q["candidates"].index(answer[q["qid"]]) for q in qs])
    keep = np.arange(len(qs)) < (600 if check else len(qs))
    return [q for q, k in zip(qs, keep) if k], pos[keep], keep


def kgm_features(split, qs):
    """the 16 KG match features with the committed constants"""
    kg = km.KG(ROOT, split)
    return km.features(kg, km.Listeners(ROOT, kg, qs))


def cfkg_rows(split, qs):
    """cf_kg_ltr_rank.Context rows (questions x 100 x ALL_FEATURES) and init scores"""
    ctx = lr.Context(ROOT, split, qs)
    return np.array([ctx.rows(q) for q in qs]), np.array([ctx.init_score(q) for q in qs])


# ---------------------------------------------------------------- the frozen trainings, with a seed
def train_kgm(X, pos, seed):
    y = np.zeros(X.shape[:2])
    y[np.arange(len(pos)), pos] = 1
    params = dict(kt.PARAMS, monotone_constraints=[1] * X.shape[2], seed=seed)
    return lgb.train(params, lgb.Dataset(X.reshape(-1, X.shape[2]), y.ravel(), group=[X.shape[1]] * len(X)), KGM_ROUNDS)


def train_cfkg(rows, init, pos, cols, seed):
    """cf_kg_ltr_tune.train on all given questions, with the early-stopping shuffle and LightGBM's seed set to seed"""
    order = list(range(len(rows)))
    random.Random(seed).shuffle(order)
    k = int(len(order) * lt.ES_SHARE)

    def ds(Q):
        Q = np.array(Q)
        y = np.zeros((len(Q), rows.shape[1]))
        y[np.arange(len(Q)), pos[Q]] = 1
        return lgb.Dataset(rows[Q][:, :, cols].reshape(-1, len(cols)), y.ravel(), group=[rows.shape[1]] * len(Q),
                           init_score=init[Q].ravel())
    return lgb.train(dict(lt.PARAMS, seed=seed), ds(order[k:]), lt.MAX_ROUNDS, valid_sets=[ds(order[:k])],
                     callbacks=[lgb.early_stopping(lt.EARLY_STOP, verbose=False)])


# ---------------------------------------------------------------- scoring (only with --registered)
def per_question(rankings, qs, answer):
    h, n = [], []
    for q in qs:
        r = rankings[q["qid"]]
        a = answer[q["qid"]]
        h.append(1.0 if a in r else 0.0)
        n.append(1 / math.log2(r.index(a) + 2) if a in r else 0.0)
    return h, n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--registered", action="store_true", help="README 3.8 is committed: run and score the test")
    ap.add_argument("--check", action="store_true", help="small run, writes nothing, reads no test answers")
    ap.add_argument("--force", action="store_true", help="run again although reports/seeds_test.json exists")
    args = ap.parse_args()
    if not args.check:
        if not args.registered:
            sys.exit("the test is scored once, after README 3.8 is committed: rerun with --registered (or --check)")
        if os.path.exists(f"{ROOT}/reports/seeds_test.json") and not args.force:
            sys.exit("reports/seeds_test.json exists: the seeds were already scored")
    s_dated, r_dated = kd.chosen(args.check)
    log(f"KG match time-valid: setting {s_dated}, {r_dated} trees (README 3.7)")

    # registered seed-2026 predictions; in --check only their presence matters
    names = ["kg_match", "kg_match_dated"] + [f"cf_kg_ltr_{v}" for v in VERSIONS] + ["random", "kg_only", "b4"]
    reg = {}
    for name in names:
        if os.path.exists(f"{PRED}/{name}_test.jsonl") or not args.check:
            reg[name] = committed(name)
        else:
            log(f"check: {name}_test.jsonl not there yet (needed for the real run)")

    vq, vpos, keep = val_data(args.check)
    tq = rd.load_questions(ROOT, "test")[:100] if args.check else rd.load_questions(ROOT, "test")
    preds = {name: {} for name in names}           # name -> seed -> {qid: top ten}
    checks = []

    # KG match, 16 features
    cache = f"{ROOT}/work/nested_cache/kgm_X_val_n{km.NICHE}_k{km.KAPPA}_l{km.LABEL_SIZE[1]}.npy"
    if os.path.exists(cache):
        VX = np.load(cache)[keep]                  # written by scripts/nested/n4_kg_match.py, same code and constants
    else:
        VX = kgm_features("val", vq)
    TX = kgm_features("test", tq)
    log(f"KG match features: validation {VX.shape}, test {TX.shape}")
    for seed in SEEDS:
        m = train_kgm(VX, vpos, seed)
        S = m.predict(TX.reshape(-1, TX.shape[2])).reshape(TX.shape[:2])
        preds["kg_match"][seed] = {q["qid"]: top10(q, S[i]) for i, q in enumerate(tq)}
    log("KG match: 6 seeds trained")

    # KG match time-valid (6 dated features, the constants chosen by item 5)
    same = (s_dated["niche"], s_dated["kappa"], s_dated["label_max"]) == (km.NICHE, km.KAPPA, km.LABEL_SIZE[1])
    VD = VX[:, :, kd.COLS] if same else kd.features("val", vq, s_dated)[2]
    TD = TX[:, :, kd.COLS] if same else kd.features("test", tq, s_dated)[2]
    for seed in SEEDS:
        m = kd.train(VD, vpos, s_dated, r_dated, seed=seed)
        S = m.predict(TD.reshape(-1, TD.shape[2])).reshape(TD.shape[:2])
        preds["kg_match_dated"][seed] = {q["qid"]: top10(q, S[i]) for i, q in enumerate(tq)}
    log("KG match time-valid: 6 seeds trained")

    # CF+KG, 4 versions
    VR, VI = cfkg_rows("val", vq)
    TR, TI = cfkg_rows("test", tq)
    log(f"CF+KG rows: validation {VR.shape}, test {TR.shape}")
    for v in VERSIONS:
        cols = lr.columns(v)[0]
        for seed in SEEDS:
            m = train_cfkg(VR, VI, vpos, cols, seed)
            S = m.predict(TR[:, :, cols].reshape(-1, len(cols)), num_iteration=m.best_iteration).reshape(TR.shape[:2]) + TI
            preds[f"cf_kg_ltr_{v}"][seed] = {q["qid"]: lr.rank(q, S[i])[:10] for i, q in enumerate(tq)}
        log(f"CF+KG {v}: 6 seeds trained")

    # Random
    for seed in NEW:
        preds["random"][seed] = {q["qid"]: sorted(q["candidates"], key=lambda a: hashlib.md5(
            (a + q["qid"] + "random" + str(seed)).encode()).hexdigest())[:10] for q in tq}

    # reproduction check of seed 2026
    for name in ["kg_match", "kg_match_dated"] + [f"cf_kg_ltr_{v}" for v in VERSIONS]:
        if name in reg and 2026 in preds[name]:
            same_top = sum(preds[name][2026][q["qid"]] == reg[name].get(q["qid"]) for q in tq)
            checks.append(f"{name}: seed 2026 retrained here gives the committed top ten for {same_top} of {len(tq)} "
                          "test questions" + (" (--check trains on 600 questions only)" if args.check else ""))
            log(checks[-1])
    if args.check:
        log("check: done, nothing written, no test answers read")
        return

    # ------------------------------------------------ write the new seeds' predictions, then score (reads test answers)
    os.makedirs(f"{PRED}/seeds", exist_ok=True)
    for name in preds:
        for seed in NEW:
            if seed in preds[name]:
                with open(f"{PRED}/seeds/{name}_s{seed}_test.jsonl", "w", encoding="utf-8") as f:
                    for qid in sorted(preds[name][seed]):
                        f.write(json.dumps({"qid": qid, "ranking": preds[name][seed][qid]}) + "\n")
    for name in reg:                                # seed 2026 = the registered predictions
        preds[name][2026] = reg[name]
    with open(f"{ROOT}/data/answer_key/answers_test.jsonl", encoding="utf-8") as f:
        answer = {r["qid"]: r["positive"] for r in map(json.loads, f)}
    pq = {(name, seed): per_question(p, tq, answer) for name in preds for seed, p in preds[name].items()}
    fixed = {"kg_only", "b4"}

    def get(name, seed):
        return pq[(name, 2026 if name in fixed else seed)]

    comps = [("kg_match", "kg_only"), ("kg_match_dated", "kg_only")] + \
            [(f"cf_kg_ltr_{v}", "b4") for v in VERSIONS] + \
            [("cf_kg_ltr_clean_kg_match_no_undated", "cf_kg_ltr_clean"),
             ("cf_kg_ltr_clean_kg_match", "cf_kg_ltr_clean_kg_match_no_undated")]
    out = {"seeds": SEEDS, "methods": {}, "comparisons": {}, "checks": checks,
           "environment": {"lightgbm": lgb.__version__, "platform": platform.platform(), "python": sys.version.split()[0]}}
    L = ["# Test results with 6 seeds (README 3.8)", "",
         "Seed 2026 = the registered main result (committed predictions). Seeds 1-5 retrain the final model with every "
         "random choice of the training changed. MostPop, KG-only and B4 have no random part.", "",
         "## Each method", "", "| method | seed 2026 | seeds 1-5 | mean ± sd (6 seeds) | min - max |", "|---|---|---|---|---|"]

    def ms(x):
        return f"{np.mean(x):.4f} ± {np.std(x, ddof=1):.4f}"
    for name in [n for n in names if n not in fixed]:
        hr = [float(np.mean(pq[(name, s)][0])) for s in SEEDS]
        nd = [float(np.mean(pq[(name, s)][1])) for s in SEEDS]
        out["methods"][name] = {"HR@10": dict(zip(map(str, SEEDS), hr)), "NDCG@10": dict(zip(map(str, SEEDS), nd))}
        L.append(f"| {name} | {hr[0]:.4f} | {', '.join(f'{x:.4f}' for x in hr[1:])} | HR {ms(hr)}, NDCG {ms(nd)} | "
                 f"{min(hr):.4f} - {max(hr):.4f} |")
    for name in sorted(fixed):
        h = float(np.mean(pq[(name, 2026)][0]))
        out["methods"][name] = {"HR@10": h, "NDCG@10": float(np.mean(pq[(name, 2026)][1]))}
        L.append(f"| {name} (no random part) | {h:.4f} | — | — | — |")
    L += ["", "## Paired differences (this - other), HR@10", "",
          "| this vs other | seed 2026 [95% CI] | seeds 1-5 | mean ± sd | significant (CI above 0) |", "|---|---|---|---|---|"]
    for a, b in comps:
        res = {s: ht.paired(*get(a, s), *get(b, s)) for s in SEEDS}
        d = [res[s]["HR@10_diff"] for s in SEEDS]
        sig = sum(res[s]["HR@10_diff_ci95"][0] > 0 for s in SEEDS)
        out["comparisons"][f"{a} vs {b}"] = {str(s): res[s] for s in SEEDS}
        L.append(f"| {a} vs {b} | {d[0]:+.4f} {res[2026]['HR@10_diff_ci95']} | {', '.join(f'{x:+.4f}' for x in d[1:])} | "
                 f"{np.mean(d):+.4f} ± {np.std(d, ddof=1):.4f} | {sig} / 6 |")
        log(f"{a} vs {b}: mean {np.mean(d):+.4f}, significant {sig}/6")
    L += ["", "## Checks", ""] + [f"- {c}" for c in checks]
    with open(f"{ROOT}/reports/seeds_test.md", "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    with open(f"{ROOT}/reports/seeds_test.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    log("-> reports/seeds_test.md, reports/seeds_test.json, outputs/predictions/seeds/")


if __name__ == "__main__":
    main()
