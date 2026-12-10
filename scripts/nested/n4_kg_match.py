"""n4_kg_match: nested 5-fold cross-validation of KG match (README 3.6, items 4 and 5). Validation only.

Settings, one changed at a time from the current ones (14 in all):
  feature constants of kg_match.py   NICHE {0, 0.25, 0.5*, 1}, KAPPA {0.5, 1*, 2}, LABEL_SIZE upper limit {200, 500*, 2000}
  LightGBM (kg_match_tune.PARAMS)    num_leaves {7, 15*, 31}, min_data_in_leaf {50, 200*, 500},
                                     lambdarank_truncation_level {10, 20*, 50}
and, for every setting, the number of trees from kg_match_tune.ROUNDS (50 ... 1000), as kg_match_tune.py does.
The constants are changed on the imported module only while the features are computed (kg_match.py itself is not edited:
cf_kg_ltr_rank.py checks a fingerprint of its code).

Inner models: for outer fold k, a setting is scored on each other fold j by the model trained on the 3 remaining folds
(each pair of left-out folds is trained once). The setting and the number of trees with the best NDCG@10 over those 4
folds wins (ties: the current setting, then fewer trees), as kg_match_tune.py chooses the number of trees. Outer models
(trained on the 4 other folds) score fold k; they are trained for every setting, which also gives each setting's plain
5-fold result and the choice on all validation.

--dated: the time-valid version (item 5), only the 6 features with time stamps: the 3 links and the 3 name-script ones.

Checks: the features of the current setting, scored with the committed fold models, must give the committed
outputs/predictions/kg_match_val.jsonl (16 features only); the current setting with the committed 500 trees should
give about the committed out-of-fold HR@10 0.588 (other machines grow other trees, README experiment 12).
Writes reports/nested/kg_match_val.md / kg_match_dated_val.md (+ .json). Caches features and every trained setting's
scores in work/nested_cache/, so an interrupted run continues where it stopped.
usage: python -X utf8 scripts/nested/n4_kg_match.py [--dated] [--quick]
"""
import argparse
import hashlib
import json
import os

import lightgbm as lgb
import numpy as np

import common as C
import kg_match as km  # noqa: E402
import kg_match_tune as kt  # noqa: E402

CURRENT = {"niche": km.NICHE, "kappa": km.KAPPA, "label_max": km.LABEL_SIZE[1],
           "num_leaves": kt.PARAMS["num_leaves"], "min_data_in_leaf": kt.PARAMS["min_data_in_leaf"],
           "lambdarank_truncation_level": kt.PARAMS["lambdarank_truncation_level"]}
CHANGES = [("niche", [0.0, 0.25, 1.0]), ("kappa", [0.5, 2.0]), ("label_max", [200, 2000]),
           ("num_leaves", [7, 31]), ("min_data_in_leaf", [50, 500]), ("lambdarank_truncation_level", [10, 50])]
DATED = ["link_direct", "link_via_artist", "link_via_label", "script_own", "script_nb", "script_lab"]
COMMITTED_ROUNDS = 500


def settings(quick):
    out = [dict(CURRENT)]
    for key, values in CHANGES:
        for v in values:
            if not quick or (key, v) in (("kappa", 2.0), ("num_leaves", 7)):
                out.append({**CURRENT, key: v})
    return out


def tag(s):
    return hashlib.md5(json.dumps(s, sort_keys=True).encode()).hexdigest()[:10]


def short(s):
    diff = [f"{k}={v}" for k, v in s.items() if v != CURRENT[k]]
    return ", ".join(diff) if diff else "current"


def features(val, s, kgs):
    """validation features for the constants of s (cached as .npy)"""
    path = C.cache_path(f"kgm_X_val_n{s['niche']}_k{s['kappa']}_l{s['label_max']}.npy")
    if os.path.exists(path):
        return np.load(path)
    old = km.KAPPA, km.LABEL_SIZE
    try:
        km.KAPPA, km.LABEL_SIZE = s["kappa"], (km.LABEL_SIZE[0], s["label_max"])
        if s["label_max"] not in kgs:
            kgs.clear()
            kgs[s["label_max"]] = km.KG(C.ROOT, "val")
        kg = kgs[s["label_max"]]
        X = km.features(kg, km.Listeners(C.ROOT, kg, val.qs, niche=s["niche"]))
    finally:
        km.KAPPA, km.LABEL_SIZE = old
    np.save(path, X)
    C.log(f"features for niche={s['niche']} kappa={s['kappa']} label_max={s['label_max']}")
    return X


def train(X, pos, s, rounds):
    y = np.zeros(X.shape[:2])
    y[np.arange(len(pos)), pos] = 1
    params = dict(kt.PARAMS, num_leaves=s["num_leaves"], min_data_in_leaf=s["min_data_in_leaf"],
                  lambdarank_truncation_level=s["lambdarank_truncation_level"], monotone_constraints=[1] * X.shape[2])
    return lgb.train(params, lgb.Dataset(X.reshape(-1, X.shape[2]), y.ravel(), group=[X.shape[1]] * len(X)), rounds)


def ndcg_hit_by_rounds(val, model, X, rows, rounds):
    """(len(rounds) x len(rows)) hit and ndcg of the answers of rows"""
    H, N = [], []
    for r in rounds:
        S = model.predict(X[rows].reshape(-1, X.shape[2]), num_iteration=r).reshape(len(rows), X.shape[1])
        h, n = C.hit_ndcg(val.answer_rank_rows(S, rows))
        H.append(h)
        N.append(n)
    return np.array(H), np.array(N)


def run_setting(val, s, X, cols, rounds, prefix):
    """inner (pair) and outer models of one setting; cached"""
    path = C.cache_path(f"{prefix}_{tag(s)}_r{rounds[-1]}.npz")
    if os.path.exists(path):
        z = np.load(path)
        return {k: z[k] for k in z.files}
    Xs = X[:, :, cols]
    rows = {j: np.where(val.fold == j)[0] for j in range(C.FOLDS)}
    out = {}
    for a, b in C.PAIRS:
        tr = np.where((val.fold != a) & (val.fold != b))[0]
        m = train(Xs[tr], val.pos[tr], s, rounds[-1])
        for j in (a, b):
            out[f"pair{a}{b}_on{j}_hit"], out[f"pair{a}{b}_on{j}_ndcg"] = ndcg_hit_by_rounds(val, m, Xs, rows[j], rounds)
    for k in range(C.FOLDS):
        tr = np.where(val.fold != k)[0]
        m = train(Xs[tr], val.pos[tr], s, rounds[-1])
        out[f"outer{k}_hit"], out[f"outer{k}_ndcg"] = ndcg_hit_by_rounds(val, m, Xs, rows[k], rounds)
    np.savez(path, **out)
    C.log(f"trained {short(s)}: 15 models")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dated", action="store_true", help="time-valid version: the 6 features with time stamps (item 5)")
    ap.add_argument("--quick", action="store_true", help="3 settings and at most 200 trees, to check that the script runs")
    args = ap.parse_args()
    val = C.Val()
    cols = [km.FEATURES.index(f) for f in DATED] if args.dated else list(range(len(km.FEATURES)))
    rounds = [r for r in kt.ROUNDS if r <= 200] if args.quick else list(kt.ROUNDS)
    name = "kg_match_dated" if args.dated else "kg_match"
    prefix = f"{name}{'_quick' if args.quick else ''}"
    grid = settings(args.quick)
    kgs, res, checks = {}, {}, []
    for s in grid:
        X = features(val, s, kgs)
        if s == CURRENT and not args.dated and not args.quick:
            S = km.score(C.ROOT, "val", val.qs, X)          # committed fold models, any machine
            committed = {}
            with open(f"{C.ROOT}/outputs/predictions/kg_match_val.jsonl", encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    committed[r["qid"]] = r["ranking"]
            same = sum([q["candidates"][j] for j in km.rank_order(q, S[i])[:10]] == committed[q["qid"]]
                       for i, q in enumerate(val.qs))
            checks.append(f"Check: the current features, scored with the committed fold models, give the committed top ten "
                          f"of kg_match_val.jsonl for {same} of {val.n} questions.")
            C.log(checks[-1])
        res[tag(s)] = run_setting(val, s, X, cols, rounds, prefix)

    def inner_ndcg(t, k, ri):
        return C.m4(np.concatenate([res[t][f"pair{min(k, j)}{max(k, j)}_on{j}_ndcg"][ri] for j in range(C.FOLDS) if j != k]))

    def outer(t, k, ri, what):
        return res[t][f"outer{k}_{what}"][ri]

    cands = [(gi, ri) for gi in range(len(grid)) for ri in range(len(rounds))]
    cur = 0
    picks, pick_settings, hit, nd = {}, {}, np.zeros(val.n), np.zeros(val.n)
    for k in range(C.FOLDS):
        gi, ri = max(cands, key=lambda c: (inner_ndcg(tag(grid[c[0]]), k, c[1]), c[0] == cur, -rounds[c[1]], -c[0]))
        picks[k] = (short(grid[gi]), rounds[ri])
        pick_settings[k] = grid[gi]
        m = val.fold == k
        hit[m], nd[m] = outer(tag(grid[gi]), k, ri, "hit"), outer(tag(grid[gi]), k, ri, "ndcg")

    def plain(t, ri):
        """plain 5-fold out-of-fold result of a setting with a fixed number of trees"""
        h, n = np.zeros(val.n), np.zeros(val.n)
        for k in range(C.FOLDS):
            m = val.fold == k
            h[m], n[m] = outer(t, k, ri, "hit"), outer(t, k, ri, "ndcg")
        return h, n

    table = []
    for gi, s in enumerate(grid):
        best_ri = max(range(len(rounds)), key=lambda ri: (C.m4(plain(tag(s), ri)[1]), -rounds[ri]))
        h, n = plain(tag(s), best_ri)
        table.append((gi, s, rounds[best_ri], C.m4(h), C.m4(n)))
    gi_all, r_all = max(((t[0], t[2]) for t in table), key=lambda c: (next(x[4] for x in table if x[0] == c[0]), c[0] == cur, -c[1], -c[0]))
    all_pick = (short(grid[gi_all]), r_all)
    if args.dated or args.quick:
        cur_ri = next(i for i, r in enumerate(rounds) if r == next(t[2] for t in table if t[0] == cur))
        cur_label = "current settings, trees chosen on all validation (not nested)"
    else:
        cur_ri = rounds.index(COMMITTED_ROUNDS)
        cur_label = f"current settings, committed {COMMITTED_ROUNDS} trees"
    cur_perq = plain(tag(grid[cur]), cur_ri)
    current = ("current", rounds[cur_ri])
    extra = checks + ["A setting here is the setting plus its number of trees: 'same as now' needs both to match.", "",
                      f"Current = {cur_label}: HR@10 {C.m4(cur_perq[0]):.4f} / NDCG@10 {C.m4(cur_perq[1]):.4f} "
                      "(committed out-of-fold on Windows: 0.588 / 0.3813)." if not args.dated else
                      f"Current = {cur_label}.", "",
                      f"Features: {', '.join(km.FEATURES[c] for c in cols)}.", "",
                      "Every setting with its best number of trees, plain 5-fold out of fold (the final setting is chosen "
                      "from this table; the differences are the rejected alternatives):", ""]
    order = sorted(table, key=lambda t: (t[4], t[0] == cur), reverse=True)
    extra += C.cv_table(val, [(f"{short(s)}, {r} trees", *plain(tag(s), rounds.index(r)), gi == gi_all, gi == cur)
                              for gi, s, r, h, n in order],
                        "NDCG@10 out of fold, ties: fewer trees; the number of trees is chosen the same way")
    title = "KG match time-valid (6 dated features)" if args.dated else "KG match (16 features)"
    L, d = C.summary_lines(f"{title}: nested choice of the setting and the number of trees", val, picks, (hit, nd),
                           cur_perq, current, all_pick, extra)
    o = C.out_dir(args.quick)
    C.write(os.path.join(o, f"{name}_val.md"), L, os.path.join(o, f"{name}_val.json"),
            {"current": CURRENT, "picks": picks, "all_pick": all_pick, "features": [km.FEATURES[c] for c in cols],
             "pick_settings": pick_settings, "all_pick_setting": grid[gi_all],
             "nested": {"HR@10": C.m4(hit), "NDCG@10": C.m4(nd)},
             "current_same_questions": {"label": cur_label, "HR@10": C.m4(cur_perq[0]), "NDCG@10": C.m4(cur_perq[1])},
             "nested_minus_current": d, "settings": [{"setting": s, "trees": r, "HR@10": h, "NDCG@10": n}
                                                     for _, s, r, h, n in table],
             "checks": checks, "environment": C.environment()})


if __name__ == "__main__":
    main()
