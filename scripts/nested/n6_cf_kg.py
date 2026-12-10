"""n6_cf_kg: fully nested 5-fold cross-validation of the learned CF + KG rankers (README 3.6, item 6). Validation only.

Versions: clean, full, clean_kg_match, clean_kg_match_no_undated (cf_kg_ltr_rank.FEATURE_SETS). Settings, one changed at a
time (9 in all): INIT_SCALE {0 (no B4 start), 2*, 8}, num_leaves {7, 15*, 31}, min_data_in_leaf {50, 200*, 500},
lambdarank_truncation_level {10, 20*, 50}. Training as cf_kg_ltr_tune.train: early stopping on 20% of the training
questions (fixed shuffle), at most 2,000 trees.

Upstream settings are nested too. Outer fold k builds its features with what items 1-5 chose for fold k on the same
other 4 folds (reports/nested/*.json):
  B4 setting (item 1)                                     -> B4 scores, z-scores, cf and cf_over_kg features, link
  hub thresholds, relation weights, paths kept (2, 3)     -> the stored paths: kg, endpoints and confirm features
  KG match constants NICHE, KAPPA, LABEL_SIZE (4 or 5)    -> the 16 kg_match features: clean_kg_match uses item 4,
                                                             clean_kg_match_no_undated item 5; the others do not use them
The paths are rebuilt with the query of kg04_find_paths.py (n2_kg_only.kept_paths); with the current settings they equal
the committed data/inputs/kg_paths_val.parquet, and the rebuilt features equal cf_kg_ltr_rank.Context's (both checked
on every run). Inner models: for outer k, a setting is scored on each other fold j by a model trained on the 3
remaining folds, with fold k's features; the best NDCG@10 over those 4 folds wins (ties: the current setting, then grid
order). The outer model (the 4 other folds, fold k's features) scores fold k.
Also reported: the current setting with the current upstream settings (plain 5-fold), every setting's plain 5-fold
result, and the choice on all validation (with the upstream settings chosen on all validation).

--fixed-upstream keeps every upstream setting at its current value (not fully nested; for comparison).
Writes reports/nested/cf_kg_<version>_val.md (+ .json). Caches features and trained models' scores in
work/nested_cache/, so an interrupted run continues where it stopped.
usage: python -X utf8 scripts/nested/n6_cf_kg.py [--versions ...] [--fixed-upstream] [--quick]
"""
import argparse
import hashlib
import json
import os
import random

import lightgbm as lgb
import numpy as np

import common as C
import b4_cf_rank as b4  # noqa: E402
import cf_kg_hybrid_rank as hy  # noqa: E402
import cf_kg_ltr_rank as lr  # noqa: E402
import cf_kg_ltr_tune as lt  # noqa: E402
import kg_match as km  # noqa: E402
import n2_kg_only as n2
import n4_kg_match as n4

CURRENT = {"init_scale": lr.INIT_SCALE, "num_leaves": lt.PARAMS["num_leaves"],
           "min_data_in_leaf": lt.PARAMS["min_data_in_leaf"],
           "lambdarank_truncation_level": lt.PARAMS["lambdarank_truncation_level"]}
CHANGES = [("init_scale", [0.0, 8.0]), ("num_leaves", [7, 31]), ("min_data_in_leaf", [50, 500]),
           ("lambdarank_truncation_level", [10, 50])]
VERSIONS = list(lr.FEATURE_SETS)
D = b4.DEFAULTS
B4_NOW = (D["algo"], D["weight"], D["alpha"], D["beta"], "-") if D["algo"] == "itemknn" else \
    (D["algo"], D["weight"], "-", "-", D["k"] or "all")
UP_NOW = {"b4": B4_NOW, "paths": (*n2.CURRENT_HUB, *n2.CURRENT_KG), "kgm": (km.NICHE, km.KAPPA, km.LABEL_SIZE[1])}
KGM_SOURCE = {"clean_kg_match": "kg_match_val.json", "clean_kg_match_no_undated": "kg_match_dated_val.json"}


def settings(quick):
    out = [dict(CURRENT)]
    for key, values in CHANGES:
        for v in values:
            if not quick or (key, v) == ("num_leaves", 7):
                out.append({**CURRENT, key: v})
    return out


def short(s):
    diff = [f"{k}={v}" for k, v in s.items() if v != CURRENT[k]]
    return ", ".join(diff) if diff else "current"


def tag(s):
    return "_".join(f"{k[:4]}{v}" for k, v in sorted(s.items()))


def up_key(u):
    return hashlib.md5(json.dumps([u["b4"], u["paths"], u["kgm"]], default=str).encode()).hexdigest()[:10]


def up_text(u):
    parts = []
    if u["b4"] != UP_NOW["b4"]:
        parts.append("B4 " + C.fmt(u["b4"]))
    if u["paths"] != UP_NOW["paths"]:
        parts.append("paths " + C.fmt(u["paths"]))
    if u["kgm"] != UP_NOW["kgm"]:
        parts.append("KG match niche/kappa/label_max " + C.fmt(u["kgm"]))
    return "; ".join(parts) if parts else "current"


# ---------------------------------------------------------------- upstream settings of every outer fold
def upstream(version, quick, fixed):
    """{fold: upstream settings} and the upstream settings chosen on all validation"""
    if fixed:
        return {k: dict(UP_NOW) for k in range(C.FOLDS)}, dict(UP_NOW), ["--fixed-upstream: every fold uses the current upstream settings"]
    dirs = [os.path.join(C.ROOT, "reports", "nested", "quick")] if quick else []
    dirs.append(os.path.join(C.ROOT, "reports", "nested"))

    def load(name):
        for d in dirs:
            if os.path.exists(os.path.join(d, name)):
                return json.load(open(os.path.join(d, name), encoding="utf-8")), os.path.relpath(os.path.join(d, name), C.ROOT)
        raise SystemExit(f"reports/nested/{name} is missing: run the items it comes from first (README 3.6), "
                         "or use --fixed-upstream")
    (b, fb), (p, fp) = load("b4_val.json"), load("kg_only_val.json")
    sources = [f"B4: {fb}", f"hub thresholds and paths: {fp}"]
    kgm = {k: UP_NOW["kgm"] for k in range(C.FOLDS)}
    kgm_all = UP_NOW["kgm"]
    if version in KGM_SOURCE:
        m, fm = load(KGM_SOURCE[version])
        kgm = {k: (s["niche"], s["kappa"], s["label_max"]) for k, s in ((int(k), s) for k, s in m["pick_settings"].items())}
        s = m["all_pick_setting"]
        kgm_all = (s["niche"], s["kappa"], s["label_max"])
        sources.append(f"KG match constants: {fm}")
    ups = {k: {"b4": tuple(b["picks"][str(k)]), "paths": tuple(p["picks"][str(k)]), "kgm": kgm[k]} for k in range(C.FOLDS)}
    all_up = {"b4": tuple(b["all_pick"]), "paths": tuple(p["all_pick"]), "kgm": kgm_all}
    return ups, all_up, sources


# ---------------------------------------------------------------- features for one set of upstream settings
class Features:
    """CF + KG feature rows for any upstream settings: one cf_kg_ltr_rank.Context per B4 setting, with its stored paths
    and kg_match features swapped for the ones of the settings asked for"""

    def __init__(self, val):
        self.val, self.ctx, self.con, self.mem = val, {}, None, {}
        self.checks = []

    def context(self, b4_setting):
        if b4_setting not in self.ctx:
            algo, weight, alpha, beta, k = b4_setting
            new = {"algo": algo, "weight": weight, "alpha": 0.0 if alpha == "-" else alpha,
                   "beta": 0.0 if beta == "-" else beta, "k": D["k"] if k == "-" else (0 if k == "all" else k)}
            old = dict(b4.DEFAULTS)
            try:
                b4.DEFAULTS.clear()
                b4.DEFAULTS.update(new)
                self.ctx[b4_setting] = lr.Context(C.ROOT, "val", self.val.qs)
            finally:
                b4.DEFAULTS.clear()
                b4.DEFAULTS.update(old)
        return self.ctx[b4_setting]

    def rows(self, u):
        """(rows: questions x 100 x ALL_FEATURES, z: B4 z-scores) for the upstream settings u (cached)"""
        key = up_key(u)
        if key in self.mem:
            return self.mem[key]
        path = C.cache_path(f"cfkg_rows_val_{key}.npz")
        if os.path.exists(path):
            z = np.load(path)
            out = (z["rows"], z["z"])
        else:
            ctx = self.context(u["b4"])
            if u == UP_NOW and not self.checks:
                original = np.array([ctx.rows(q) for q in self.val.qs])
            if self.con is None:
                self.con = n2.open_paths()
            paths = n2.kept_paths(self.con, *u["paths"])
            kg, starts = {}, {}
            for qid, c, _, via, start, _, r1, r2, s, n_all in paths:        # as cf_kg_hybrid_rank.load_kg
                f = kg.setdefault((qid, c), {"sum": 0.0, "max": 0.0, "n_all": 0, "groups": [0] * len(hy.EDGE_GROUPS)})
                f["sum"] += s
                f["max"] = max(f["max"], s)
                f["n_all"] = n_all
                for i, (_, test, _) in enumerate(hy.EDGE_GROUPS):
                    if test(via, r1, r2):
                        f["groups"][i] += 1
                        break
                starts.setdefault((qid, c), []).append(start)
            niche, kappa, label_max = u["kgm"]
            X = n4.features(self.val, {"niche": niche, "kappa": kappa, "label_max": label_max}, {})
            saved = ctx.kg, ctx.starts, ctx.kg_match
            ctx.kg, ctx.starts, ctx.kg_match = kg, starts, {q["qid"]: X[i] for i, q in enumerate(self.val.qs)}
            try:
                rows = np.array([ctx.rows(q) for q in self.val.qs])
            finally:
                ctx.kg, ctx.starts, ctx.kg_match = saved
            if u == UP_NOW and not self.checks:
                ref = self.con.execute(f"""SELECT qid, candidate, path_rank, via, start_artist, mid, rel1, rel2, score, n_paths_all
                    FROM read_parquet('{C.ROOT}/data/inputs/kg_paths_val.parquet') ORDER BY qid, candidate, path_rank""").fetchall()
                self.checks += [f"Check: the rebuilt paths of the current settings {'equal' if paths == ref else 'DIFFER FROM'} "
                                "data/inputs/kg_paths_val.parquet.",
                                f"Check: the rebuilt features of the current settings {'equal' if np.array_equal(rows, original) else 'DIFFER FROM'} "
                                "cf_kg_ltr_rank.Context's."]
                for c in self.checks:
                    C.log(c)
            v = np.array([[ctx.cf[q["qid"]][c] for c in q["candidates"]] for q in self.val.qs], dtype=np.float64)
            zs = np.array([(x - x.mean()) / (x.std() or 1.0) for x in v])
            np.savez(path, rows=rows, z=zs)
            out = (rows, zs)
            C.log(f"features for upstream settings: {up_text(u)}")
        if len(self.mem) >= 2:
            self.mem.pop(next(iter(self.mem)))
        self.mem[key] = out
        return out


# ---------------------------------------------------------------- training
def train(rows, z, val, idx, cols, s):
    """cf_kg_ltr_tune.train with the setting s: early stopping on 20% of idx (fixed shuffle), trained on the rest"""
    order = list(idx)
    random.Random(lt.FOLD_SEED).shuffle(order)
    k = int(len(order) * lt.ES_SHARE)
    params = dict(lt.PARAMS, num_leaves=s["num_leaves"], min_data_in_leaf=s["min_data_in_leaf"],
                  lambdarank_truncation_level=s["lambdarank_truncation_level"])

    def ds(Q):
        Q = np.array(Q)
        y = np.zeros((len(Q), rows.shape[1]))
        y[np.arange(len(Q)), val.pos[Q]] = 1
        return lgb.Dataset(rows[Q][:, :, cols].reshape(-1, len(cols)), y.ravel(), group=[rows.shape[1]] * len(Q),
                           init_score=(s["init_scale"] * z[Q]).ravel())
    return lgb.train(params, ds(order[k:]), lt.MAX_ROUNDS, valid_sets=[ds(order[:k])],
                     callbacks=[lgb.early_stopping(lt.EARLY_STOP, verbose=False)])


def evaluate(model, rows, z, val, idx, cols, s):
    S = model.predict(rows[idx][:, :, cols].reshape(-1, len(cols)), num_iteration=model.best_iteration)
    S = S.reshape(len(idx), rows.shape[1]) + s["init_scale"] * z[idx]
    return C.hit_ndcg(val.answer_rank_rows(S, idx))


class Runs:
    """scores of trained models, cached per (version, upstream settings, setting); trained only when asked for"""

    def __init__(self, val, feats, version, cols, quick):
        self.val, self.feats, self.version, self.cols = val, feats, version, cols
        self.prefix = f"cfkg_{version}{'_quick' if quick else ''}"
        self.data = {}

    def get(self, u, s, pairs=(), outers=()):
        """{'pair{a}{b}_on{j}': (hit, ndcg), 'outer{k}': (hit, ndcg, trees)} for the requested models"""
        path = C.cache_path(f"{self.prefix}_{up_key(u)}_{tag(s)}.npz")
        key = (up_key(u), tag(s))
        if key not in self.data:
            self.data[key] = dict(np.load(path)) if os.path.exists(path) else {}
        d, val = self.data[key], self.val
        todo_p = [p for p in pairs if f"pair{p[0]}{p[1]}_on{p[0]}_hit" not in d]
        todo_o = [k for k in outers if f"outer{k}_hit" not in d]
        if todo_p or todo_o:
            rows, z = self.feats.rows(u)
            fold_rows = {j: np.where(val.fold == j)[0] for j in range(C.FOLDS)}
            for a, b in todo_p:
                m = train(rows, z, val, np.where((val.fold != a) & (val.fold != b))[0], self.cols, s)
                for j in (a, b):
                    d[f"pair{a}{b}_on{j}_hit"], d[f"pair{a}{b}_on{j}_ndcg"] = evaluate(m, rows, z, val, fold_rows[j], self.cols, s)
            for k in todo_o:
                m = train(rows, z, val, np.where(val.fold != k)[0], self.cols, s)
                d[f"outer{k}_hit"], d[f"outer{k}_ndcg"] = evaluate(m, rows, z, val, fold_rows[k], self.cols, s)
                d[f"outer{k}_trees"] = np.array([m.best_iteration])
            np.savez(path, **d)
            C.log(f"{self.version}: {short(s)}, upstream {up_text(u)}: trained {len(todo_p) + len(todo_o)} models")
        return d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--versions", nargs="+", default=VERSIONS, choices=VERSIONS)
    ap.add_argument("--fixed-upstream", action="store_true", help="keep B4, paths and KG match constants at their current values")
    ap.add_argument("--quick", action="store_true", help="2 settings, clean_kg_match_no_undated only")
    args = ap.parse_args()
    val = C.Val()
    feats = Features(val)
    tuning = json.load(open(f"{C.ROOT}/reports/cf_kg_ltr_tuning_val.json", encoding="utf-8"))
    checks = [f"Check: kg_match feature code {lr.kg_match_code()} "
              f"{'matches' if tuning['settings'].get('kg_match_code') == lr.kg_match_code() else 'DOES NOT match'} the committed models.",
              "Check: feature names of every version " +
              ("match" if all(tuning["final_models"][v]["features"] == lr.columns(v)[1] for v in VERSIONS) else "DO NOT match")
              + " reports/cf_kg_ltr_tuning_val.json."]
    for c in checks:
        C.log(c)
    grid = settings(args.quick)
    versions = ["clean_kg_match_no_undated"] if args.quick else args.versions
    for version in versions:
        ups, all_up, sources = upstream(version, args.quick, args.fixed_upstream)
        cols = lr.columns(version)[0]
        runs = Runs(val, feats, version, cols, args.quick)
        rows_now, z_now = feats.rows(UP_NOW)
        b4_perq = C.hit_ndcg(val.answer_rank(z_now))           # B4's own ranking (the z-score keeps its order)
        b4_check = (f"Check: B4's scores give HR@10 {C.m4(b4_perq[0]):.4f} / NDCG@10 {C.m4(b4_perq[1]):.4f} "
                    "(committed 0.716 / 0.4798).")
        C.log(b4_check)

        def results(gi, k):
            """the models outer fold k needs for setting gi: 4 inner pairs and its outer model, with fold k's features"""
            pairs = [(min(k, j), max(k, j)) for j in range(C.FOLDS) if j != k]
            return runs.get(ups[k], grid[gi], pairs=pairs, outers=[k])

        picks, hit, nd = {}, np.zeros(val.n), np.zeros(val.n)
        for k in range(C.FOLDS):
            inner = {gi: C.m4(np.concatenate([results(gi, k)[f"pair{min(k, j)}{max(k, j)}_on{j}_ndcg"]
                                              for j in range(C.FOLDS) if j != k])) for gi in range(len(grid))}
            gi = max(range(len(grid)), key=lambda g: (inner[g], g == 0, -g))
            picks[k] = short(grid[gi])
            m = val.fold == k
            r = results(gi, k)
            hit[m], nd[m] = r[f"outer{k}_hit"], r[f"outer{k}_ndcg"]

        def plain(gi, u):
            r = runs.get(u, grid[gi], outers=range(C.FOLDS))
            h, n = np.zeros(val.n), np.zeros(val.n)
            for k in range(C.FOLDS):
                m = val.fold == k
                h[m], n[m] = r[f"outer{k}_hit"], r[f"outer{k}_ndcg"]
            return h, n, [int(r[f"outer{k}_trees"][0]) for k in range(C.FOLDS)]

        table = [(gi, *plain(gi, UP_NOW)) for gi in range(len(grid))]
        table_all = table if all_up == UP_NOW else [(gi, *plain(gi, all_up)) for gi in range(len(grid))]
        gi_all = max(range(len(grid)), key=lambda g: (C.m4(table_all[g][2]), g == 0, -g))
        cur = table[0][1:3]
        vs_b4, cur_vs_b4 = C.compare((hit, nd), b4_perq), C.compare(cur, b4_perq)
        extra = checks + feats.checks + [b4_check, "", "Upstream settings of each outer fold (chosen on the same other 4 folds by items 1-5; "
                                          "the features of that fold were rebuilt with them):", ""] + \
            [f"- fold {k}: {up_text(ups[k])}" for k in range(C.FOLDS)] + \
            [f"- all validation: {up_text(all_up)}", "", "Read from: " + "; ".join(sources) + ".", "",
             "| | HR@10 | NDCG@10 | HR@10 vs B4 [95% CI] | NDCG@10 vs B4 [95% CI] |", "|---|---|---|---|---|",
             f"| B4 | {C.m4(b4_perq[0]):.4f} | {C.m4(b4_perq[1]):.4f} | — | — |",
             f"| current setting and upstream (plain 5-fold, folds of kg_match.fold_of) | {C.m4(cur[0]):.4f} | {C.m4(cur[1]):.4f} | "
             f"{cur_vs_b4['HR@10_diff']:+.4f} {cur_vs_b4['HR@10_diff_ci95']} | {cur_vs_b4['NDCG@10_diff']:+.4f} {cur_vs_b4['NDCG@10_diff_ci95']} |",
             f"| fully nested | {C.m4(hit):.4f} | {C.m4(nd):.4f} | {vs_b4['HR@10_diff']:+.4f} {vs_b4['HR@10_diff_ci95']} | "
             f"{vs_b4['NDCG@10_diff']:+.4f} {vs_b4['NDCG@10_diff_ci95']} |", "",
             f"Every setting with the upstream settings chosen on all validation ({up_text(all_up)}), plain 5-fold out "
             "of fold (the final setting is chosen from this table; the differences are the rejected alternatives). "
             "Trees per outer fold come from early stopping:", ""]
        order = sorted(table_all, key=lambda t: (C.m4(t[2]), t[0] == 0), reverse=True)
        extra += C.cv_table(val, [(f"{short(grid[gi])} (trees {', '.join(map(str, t))})", h, n, gi == gi_all, gi == 0)
                                  for gi, h, n, t in order], "NDCG@10 out of fold")
        L, d = C.summary_lines(f"CF+KG {version}: fully nested choice of the setting", val, picks, (hit, nd), cur, "current",
                               short(grid[gi_all]), extra)
        o = C.out_dir(args.quick)
        name = f"cf_kg_{version}{'_fixed_upstream' if args.fixed_upstream else ''}_val"
        C.write(os.path.join(o, f"{name}.md"), L, os.path.join(o, f"{name}.json"),
                {"version": version, "current": CURRENT, "picks": picks, "all_pick": short(grid[gi_all]),
                 "upstream": {str(k): ups[k] for k in ups}, "upstream_all_val": all_up, "upstream_sources": sources,
                 "nested": {"HR@10": C.m4(hit), "NDCG@10": C.m4(nd)},
                 "current_same_questions": {"HR@10": C.m4(cur[0]), "NDCG@10": C.m4(cur[1])},
                 "nested_minus_current": d, "nested_minus_B4": vs_b4, "current_minus_B4": cur_vs_b4,
                 "settings": [{"setting": grid[gi], "HR@10": C.m4(h), "NDCG@10": C.m4(n), "trees": t} for gi, h, n, t in table],
                 "checks": checks + feats.checks, "environment": C.environment()})


if __name__ == "__main__":
    main()
