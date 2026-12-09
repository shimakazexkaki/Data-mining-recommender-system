"""cf_kg_ltr_rank: CF + KG as a learned ranker (README experiment 12). No LLM.

The model starts from B4's ranking and only learns corrections. Each candidate gets one row of features (below); a
LightGBM LambdaRank model scores the row, and its output is ADDED to INIT_SCALE x (B4 score as a z-score within the
question). With no useful KG signal the corrections stay near 0 and the ranking stays B4's.

Feature groups. Everything comes from data/inputs/, and the KG always uses the split's own cut (README section 7):
validation uses kg_paths_val and the *_val columns (cut 2025-01-01), test uses kg_paths_test and ok_strict
(cut 2025-07-01). The candidate's edge counts are recomputed from the edge tables with that cut: same definition as
n_artist_edges / n_label_edges in kg/artist_attributes.parquet, but those stored columns use the test cut, so they are
NOT read (on test the recomputed counts equal them).
  cf          B4's score (several scalings), its rank in the question, how peaked B4 is in the question
  kg          the path features of cf_kg_hybrid_rank (paths per edge group, path scores), the rank by KG score, the
              candidate's number of artist edges and label edges
  cf_over_kg  how much this user's CF neighbourhood plays the candidate's KG neighbours (artists one edge away):
              B4's affinity of the user to each neighbour, weighted by the relation (member 1.0 ... other 0.3)
  endpoints   who the candidate's paths start from: 2024 listeners of the start artist (niche start = stronger),
              how much the user plays it, whether any start is a cold artist, number of distinct starts
  confirm     whether the two ends of each path also share listeners: B4's own link between candidate and start
  extra       (--features full only) 2024 popularity, number of liked artists, genres / area overlap with the
              artists the user plays. Genres and area have no timestamps (README section 7, known issue 5).
  kg_match    (--features clean_kg_match only) the 16 features of kg_match.py (README experiment 13): KG links between
              the candidate and every artist the user played in 2024, and how over-represented the candidate's genres,
              area, decade, name script and type are among those artists. Genres, area, years and types have no
              timestamps (known issue 5).
--features clean = cf + kg + cf_over_kg + endpoints + confirm;   full = clean + extra;
           clean_kg_match = clean + kg_match, the main version (README section 3.5, step 4);
           clean_kg_match_no_undated = clean_kg_match without the 10 kg_match features that read genres, area,
           era or type (UNDATED_ALL), a control.

The model file comes from cf_kg_ltr_tune.py, which trains it on validation answers (the only script here that reads
data/answer_key/, and only answers_val). This script reads only data/inputs/ and that model file. It refuses a
clean_kg_match model when the kg_match.py code or constants behind the 16 features changed after training.
--split val scores with the final model, which has seen every validation answer: use it only to check the pipeline.
The fair validation numbers are the out-of-fold predictions written by cf_kg_ltr_tune.py. Run --split test once,
after the settings are final.

usage:
  python scripts/cf_kg_ltr_rank.py --split test --features clean_kg_match   -> outputs/predictions/cf_kg_ltr_clean_kg_match_test.jsonl
  python scripts/cf_kg_ltr_rank.py --split test --features clean
  python scripts/cf_kg_ltr_rank.py --split test --features full
  python scripts/cf_kg_ltr_rank.py --split test --features clean_kg_match_no_undated
"""
import argparse
import hashlib
import inspect
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b4_cf_rank as b4  # noqa: E402
import cf_kg_hybrid_rank as hy  # noqa: E402
import kg_match as km  # noqa: E402
import rank_data as rd  # noqa: E402

INIT_SCALE = 2.0                      # the learned corrections are added to INIT_SCALE x B4's z-score
COLD_MAX_LISTENERS = 22               # README section 7: cold = 3-22 listeners in 2024
RELATION_WEIGHT = {"member_of": 1.0, "collaboration": 0.9, "co_credited": 0.8, "other": 0.3}   # as kg04
OK_COLUMN = {"val": "ok_strict_val", "test": "ok_strict"}                                     # each split its own cut

GROUPS = {
    "cf": ["cf / max cf in question", "ln(1 + cf)", "cf rank", "cf z-score in question",
           "question: top-1 / top-2 cf", "question: cf entropy"],
    "kg": list(hy.FEATURES[2:]) + ["kg rank", "kg score / max in question", "question: candidates with a path",
                                   "question: max kg score", "ln(1 + artist edges)", "ln(1 + label edges)"],
    "cf_over_kg": ["cf over KG: sum / max cf", "cf over KG: max / max cf", "cf over KG: neighbours played"],
    "endpoints": ["endpoints: min 2024 listeners of start", "endpoints: max ln(1 + user plays of start)",
                  "endpoints: any cold start", "endpoints: distinct starts"],
    "confirm": ["confirm: max link / max cf", "confirm: share of paths with a link"],
    "extra": ["2024 listeners", "ln(1 + 2024 plays)", "question: ln(1 + liked artists)",
              "genre overlap (play-weighted, / profile)", "genres matched", "has genres",
              "ln(1 + liked artists in the same area)", "has area"],
    "kg_match": [f"kg match: {f}" for f in km.FEATURES],
}
FEATURE_SETS = {"clean": ["cf", "kg", "cf_over_kg", "endpoints", "confirm"],
                "full": ["cf", "kg", "cf_over_kg", "endpoints", "confirm", "extra"],
                "clean_kg_match": ["cf", "kg", "cf_over_kg", "endpoints", "confirm", "kg_match"],
                "clean_kg_match_no_undated": ["cf", "kg", "cf_over_kg", "endpoints", "confirm", "kg_match"]}
ALL_FEATURES = [f for g in GROUPS.values() for f in g]
# the kg_match features that read genres, area, era or type, which have no timestamps (known issue 5): the candidate's
# own 4, then those of its KG neighbours and label mates
UNDATED = [f"kg match: {f}" for f in ("genre_own", "area_own", "era_own", "type_own")]
UNDATED_ALL = UNDATED + [f"kg match: {a}_{w}" for a in ("genre", "area", "era") for w in ("nb", "lab")]
DROP = {"clean_kg_match_no_undated": UNDATED_ALL}       # the control version of README 3.5, step 4


def columns(feature_set, drop=()):
    """indices into ALL_FEATURES for a feature set (or for a list of group names), leaving out the names in drop"""
    if isinstance(feature_set, str):
        groups, drop = FEATURE_SETS[feature_set], [*drop, *DROP.get(feature_set, ())]
    else:
        groups = feature_set
    names = [f for g in groups for f in GROUPS[g] if f not in drop]
    return [ALL_FEATURES.index(f) for f in names], names


def kg_match_code():
    """fingerprint of the kg_match.py code and constants that compute the 16 kg_match features: cf_kg_ltr_tune.py keeps
    it in the json, and main() refuses a model trained on features from other code"""
    parts = [inspect.getsource(f) for f in (km.KG, km.Listeners, km.features, km.scale_rows, km.one_hot, km.name_script)]
    parts += [f"{c} = {getattr(km, c)!r}" for c in ("OK_COLUMN", "RELATION_WEIGHT", "NICHE", "LABEL_SIZE", "KAPPA", "FEATURES")]
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()[:16]


class Context:
    """everything the features need for one split, loaded once"""

    def __init__(self, root, split, qs):
        t0 = time.time()
        self.root, self.split, self.qs = root, split, qs
        d = b4.DEFAULTS
        X, users, artists = b4.load_matrix(root, d["weight"])
        self.G = b4.build_g(X, d["algo"], d["alpha"], d["beta"], d["k"])
        sc = b4.Scorer(X, users, artists)
        self.cf = {q["qid"]: sc.rank(self.G, q)[1] for q in qs}
        self.uidx = {int(u): i for i, u in enumerate(users)}
        self.aidx = {a: j for j, a in enumerate(artists)}
        Xc = X.tocsc()
        self.ip, self.ind = Xc.indptr, Xc.indices
        # B4's per-pair link (binary, alpha 1.5, beta 2): |a|^-alpha * sum over shared listeners v of |v|^-beta
        self.col_w = (b4.col_norms(X) ** -d["alpha"]).astype(np.float64)
        self.row_w = (b4.row_norms(X) ** -d["beta"]).astype(np.float64)
        qids = [q["qid"] for q in qs]
        self.kg = hy.load_kg(root, split, qids)
        con = rd._con()
        con.execute("CREATE TABLE c (artist VARCHAR)")
        cands = {c for q in qs for c in q["candidates"]}
        con.executemany("INSERT INTO c VALUES (?)", [(x,) for x in cands])
        ok = OK_COLUMN[split]
        self.nbr = {}
        for a, n, rel in con.execute(f"""
                SELECT e.src, e.dst, e.rel FROM read_parquet('{root}/data/inputs/kg/edges_artist/*.parquet') e
                JOIN c ON c.artist = e.src WHERE e.{ok}""").fetchall():
            self.nbr.setdefault(a, []).append((n, rel))
        self.n_labels = dict(con.execute(f"""
                SELECT e.artist, count(*) FROM read_parquet('{root}/data/inputs/kg/edges_label/*.parquet') e
                JOIN c USING (artist) WHERE e.{ok} GROUP BY 1""").fetchall())
        con.execute("CREATE TABLE q (qid VARCHAR)")
        con.executemany("INSERT INTO q VALUES (?)", [(x,) for x in qids])
        self.starts = {}
        for qid, c, a in con.execute(f"""
                SELECT p.qid, p.candidate, p.start_artist FROM read_parquet('{root}/data/inputs/kg_paths_{split}.parquet') p
                JOIN q USING (qid)""").fetchall():
            self.starts.setdefault((qid, c), []).append(a)
        self.liked = rd.load_liked(root, list({q["user_id"] for q in qs}), top_k=10 ** 6)  # every artist >= 5 plays
        need = cands | {a for v in self.liked.values() for a, _ in v}
        self.attrs = rd.load_attrs(root, need, split)
        self.pop = {a: (l or 0, p or 0) for a, l, p in con.execute(
            f"SELECT artist, listeners_2024, plays_2024 FROM read_parquet('{root}/data/inputs/artist_popularity_2024.parquet')"
        ).fetchall()}
        self.profile = {}
        for u, lst in self.liked.items():
            gw, area = {}, {}
            for a, p in lst:
                w = math.log1p(p)
                for g in self.attrs.get(a, {}).get("genres") or []:
                    gw[g.lower()] = gw.get(g.lower(), 0.0) + w
                x = self.attrs.get(a, {}).get("area")
                if x:
                    area[x] = area.get(x, 0) + 1
            self.profile[u] = (gw, area, sum(math.log1p(p) for _, p in lst) or 1.0, {a: p for a, p in lst})
        kgm = km.KG(root, split)                         # kg_match.py builds its KG with the same cut (OK_COLUMN)
        X = km.features(kgm, km.Listeners(root, kgm, qs))  # questions x candidates (in q["candidates"] order) x 16
        self.kg_match = {q["qid"]: X[k] for k, q in enumerate(qs)}
        print(f"features for {len(qs)} {split} questions: data loaded in {time.time() - t0:.0f} s", flush=True)

    def _affinity(self, g, a):
        j = self.aidx.get(a)
        return 0.0 if j is None else float(g[self.ind[self.ip[j]:self.ip[j + 1]]].sum())

    def _link(self, c, a):
        jc, ja = self.aidx.get(c), self.aidx.get(a)
        if jc is None or ja is None:
            return 0.0
        shared = np.intersect1d(self.ind[self.ip[jc]:self.ip[jc + 1]], self.ind[self.ip[ja]:self.ip[ja + 1]],
                                assume_unique=True)
        return float(self.col_w[ja] * self.row_w[shared].sum())

    def rows(self, q):
        """ALL_FEATURES for every candidate of q, in q["candidates"] order"""
        qid, u, C = q["qid"], q["user_id"], q["candidates"]
        s = self.cf[qid]
        v = np.array([s[c] for c in C], dtype=np.float64)
        m = v.max() or 1.0
        rank = {c: i + 1 for i, c in enumerate(hy.order_by(q, s))}
        top = np.sort(v)[::-1]
        top12 = top[0] / top[1] if top[1] > 0 else 10.0
        p = v / v.sum() if v.sum() > 0 else np.full(len(v), 1 / len(v))
        entropy = float(-(p[p > 0] * np.log(p[p > 0])).sum() / math.log(len(v)))
        mu, sd = v.mean(), v.std() or 1.0
        ks = hy.kg_score(self.kg, q)
        kmax = max(ks.values()) or 1.0
        krank = {c: i + 1 for i, c in enumerate(hy.order_by(q, ks))}
        n_path = sum(1 for c in C if ks[c] > 0)
        base = hy.features(q, s, self.kg)                     # cf_kg_hybrid_rank.FEATURES, first two are cf
        g_user = self.G[self.uidx[int(u)]]
        gw, area, tot, plays = self.profile.get(u, ({}, {}, 1.0, {}))
        out = []
        for i, c in enumerate(C):
            cf_f = [s[c] / m, math.log1p(s[c]), rank[c], (s[c] - mu) / sd, top12, entropy]
            kg_f = list(base[i][2:]) + [krank[c], ks[c] / kmax, n_path, kmax,
                                        math.log1p(len(self.nbr.get(c, []))), math.log1p(self.n_labels.get(c, 0))]
            aff = [RELATION_WEIGHT.get(r, 0.3) * self._affinity(g_user, n) for n, r in self.nbr.get(c, [])]
            ckg_f = [sum(aff) / m, (max(aff) if aff else 0.0) / m, sum(1 for x in aff if x > 0)]
            st = self.starts.get((qid, c), [])
            lis = [self.pop.get(a, (0, 0))[0] for a in st]
            end_f = [min(lis) if lis else 0, max((math.log1p(plays.get(a, 0)) for a in st), default=0.0),
                     float(any(0 < x <= COLD_MAX_LISTENERS for x in lis)), len(set(st))]
            lk = [self._link(c, a) for a in st]
            con_f = [(max(lk) if lk else 0.0) / m, (sum(1 for x in lk if x > 0) / len(lk)) if lk else 0.0]
            at = self.attrs.get(c, {})
            gs = {x.lower() for x in (at.get("genres") or [])}
            ex_f = [self.pop.get(c, (0, 0))[0], math.log1p(self.pop.get(c, (0, 0))[1]),
                    math.log1p(len(self.liked.get(u, []))), sum(gw.get(x, 0.0) for x in gs) / tot,
                    sum(1 for x in gs if x in gw), float(bool(gs)),
                    math.log1p(area.get(at.get("area"), 0)) if at.get("area") else 0.0, float(bool(at.get("area")))]
            out.append(cf_f + kg_f + ckg_f + end_f + con_f + ex_f + list(self.kg_match[qid][i]))
        return np.array(out, dtype=np.float64)

    def init_score(self, q):
        """INIT_SCALE x B4's score as a z-score within the question (the model learns corrections on top)"""
        v = np.array([self.cf[q["qid"]][c] for c in q["candidates"]], dtype=np.float64)
        return INIT_SCALE * (v - v.mean()) / (v.std() or 1.0)


def rank(q, score):
    """candidates of q by score, ties by md5 as in kg_only_rank.py"""
    return [c for _, c in sorted(zip(-np.asarray(score), q["candidates"]), key=lambda t: (t[0], hy.tie(t[1], q["qid"])))]


def load_model(R, features):
    """the committed final model of a feature set, refused when it no longer matches the feature code"""
    import lightgbm as lgb
    path = f"{R}/reports/cf_kg_ltr_{features}_model.txt"
    if not os.path.exists(path):
        sys.exit(f"{path} is missing: run python scripts/cf_kg_ltr_tune.py first")
    tuning = json.load(open(f"{R}/reports/cf_kg_ltr_tuning_val.json", encoding="utf-8"))
    if tuning["final_models"][features]["features"] != columns(features)[1]:
        sys.exit(f"{path} was trained with other features: rerun python scripts/cf_kg_ltr_tune.py")
    if "kg_match" in FEATURE_SETS[features] and tuning["settings"].get("kg_match_code") != kg_match_code():
        sys.exit(f"{path} was trained with other kg_match features: the kg_match.py code or constants behind them "
                 "changed since (comments count). Restore the version it was trained with (git log -p -- scripts/kg_match.py), "
                 "or, before any test run, retrain with python scripts/cf_kg_ltr_tune.py . --ablation (README 3.5, step 4)")
    with open(path, encoding="utf-8") as f:   # text mode turns Windows line endings (git checkout) back into \n;
        return lgb.Booster(model_str=f.read())  # LightGBM's own file reader fails on \r\n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=".")
    ap.add_argument("--split", required=True, choices=["val", "test"])
    ap.add_argument("--features", default="clean_kg_match", choices=list(FEATURE_SETS))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--name", default=None)
    args = ap.parse_args()
    if args.limit and not args.name:
        ap.error("--limit writes only some of the questions: give that file its own --name")
    R, t0 = args.root, time.time()
    model = load_model(R, args.features)
    cols, _ = columns(args.features)
    qs = rd.select_questions(rd.load_questions(R, args.split), args.limit)
    ctx = Context(R, args.split, qs)
    name = args.name or f"cf_kg_ltr_{args.features}"
    os.makedirs(f"{R}/outputs/predictions", exist_ok=True)
    out = f"{R}/outputs/predictions/{name}_{args.split}.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        for q in sorted(qs, key=lambda x: x["qid"]):
            sc = model.predict(ctx.rows(q)[:, cols]) + ctx.init_score(q)
            f.write(json.dumps({"qid": q["qid"], "ranking": rank(q, sc)[:10]}) + "\n")
    note = " (final model has seen every validation answer: pipeline check only)" if args.split == "val" else ""
    print(f"{len(qs)} questions -> {out}{note} | {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
