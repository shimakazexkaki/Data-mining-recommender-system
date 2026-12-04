"""kg_match: how well each candidate fits this listener, judged from the knowledge graph and the listener's own plays.
No LLM. Other listeners only count through listeners_2024 (how many people play an artist) and the co-credited edges.

kg_only_rank.py scores a candidate by its (at most 3) stored paths, so it has nothing to say about the 4 out of 5
candidates without a path. This script compares the candidate with ALL artists the listener played in 2024 and writes
two things: a ranking of the 100 candidates, and the evidence behind the best ones in words. llm_rank.py --method match
puts that evidence into the prompt.

The listener. Every artist played in 2024 counts log2(1 + plays) / listeners_2024^0.5 (an artist few people play says
more about taste than one everybody plays), rescaled so that each listener keeps the same total weight.

16 features per candidate. Higher always means a better fit:
  link_direct       KG edges between the candidate and the listener's artists (weights as in kg04: member 1.0,
                    collaboration 0.9, co-credited 0.8, other 0.3)
  link_via_artist   both are linked to the same artist; that artist counts 1 / (number of artists linked to it)
  link_via_label    both are on the same record label of 2-500 artists; the label counts 1 / (number of artists on it)
  genre, area, era  how over-represented the candidate's genres, area and decade of birth or formation are among the
                    listener's artists: log of (the listener's weight on the value / the weight expected if the listener
                    chose among cold artists at random), both + KAPPA, so a value too rare to be expected says nothing
                    when it is missing. Three features each: _own uses the candidate's own facts, _nb the facts of the
                    artists linked to it in the KG, _lab the facts of its label mates (59% of the candidates have no
                    genre of their own; with _nb and _lab 83% have something to compare)
  script (3), type  the same for the script of the name (latin, japanese, hangul, ...) and for person / group

Time filter: the KG always uses the split's own cut, as everywhere else (README section 7): val reads ok_strict_val, test
reads ok_strict. Genres, area, years and types have no time stamps (README section 7, known issue 5).

The score comes from a small LightGBM ranker that kg_match_tune.py trains on validation answers. All features are
constrained to be monotone: a higher feature never lowers the score. Missing data can still raise it, because a missing
value counts 0 and most candidates are below 0 (README section 7, known issue 8). This script reads only data/inputs/ and
the model files. VALIDATION IS ALWAYS OUT-OF-FOLD: each val question is scored by the fold model that never saw its answer
(fold_of), so the val output is fair input for the LLM methods. Test is scored by the model trained on all of val.

Outputs:
  data/processed/kg_match_<split>.parquet         qid, candidate, rank, score, p, own, links, around
        p = the model's chance (sums to 1 over the 100 candidates) that this is the artist the listener starts playing;
        own, links, around = the evidence in words, for the N_FACTS best candidates of a question (NULL for the rest)
  data/processed/kg_match_taste_<split>.parquet   qid, taste: what stands out in the listener's artists, in words
  outputs/predictions/kg_match_<split>.jsonl      the ranking as a prediction file (a KG-only method without an LLM)

usage:
  python scripts/kg_match.py --split val      # about 1.5 minutes on a laptop CPU
  python scripts/kg_match.py --split test     # after the settings are final; scored once with 06_evaluate.py
"""
import argparse
import hashlib
import json
import os
import sys
import time
import unicodedata

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import scipy.sparse as sp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rank_data as rd  # noqa: E402

OK_COLUMN = {"val": "ok_strict_val", "test": "ok_strict"}
RELATION_WEIGHT = {"member_of": 1.0, "collaboration": 0.9, "co_credited": 0.8, "other": 0.3}   # as kg04
NICHE = 0.5                # the exponent of listeners_2024 in the listener's weights
LABEL_SIZE = (2, 500)      # labels with fewer or more artists (of those played in 2024) are ignored
KAPPA = 1.0                # smoothing of the over-representation (in units of listener weight)
FOLDS = 5
PROFILE = ["genre", "area", "era", "script"]
FEATURES = (["link_direct", "link_via_artist", "link_via_label"]
            + [f"{kind}_{src}" for kind in PROFILE for src in ("own", "nb", "lab")] + ["type_own"])
N_FACTS = 40               # candidates per question that get their evidence written out
MAX_LINKS = {"direct": 2, "artist": 1, "label": 2}     # links written out per candidate, at most MAX_LINKS_ALL in total
MAX_LINKS_ALL = 3
TYPICAL = 1.5              # texts only: values between 1 / 1.5 and 1.5 times as common as usual get no number


def model_path(root, which):
    return f"{root}/reports/kg_match_model_{which}.txt"          # which = fold0 ... fold4, final


def fold_of(qid):
    return int(hashlib.md5(f"fold|{qid}".encode()).hexdigest(), 16) % FOLDS


# ---------------------------------------------------------------- sparse helpers
def scale_rows(M, to=None):
    """every non-empty row rescaled to sum to 1 (or to the given totals)"""
    s = np.asarray(M.sum(axis=1)).ravel()
    to = np.ones_like(s) if to is None else to
    return (sp.diags(np.divide(to, s, out=np.zeros_like(s), where=s > 0)) @ M).tocsr()


def one_hot(pairs, n):
    """[(row, value), ...] -> (n x values) 0/1 matrix, sorted value names"""
    values = sorted({v for _, v in pairs})
    col = {v: j for j, v in enumerate(values)}
    pairs = sorted({(i, col[v]) for i, v in pairs})
    i, j = np.array(pairs).T
    return sp.csr_matrix((np.ones(len(pairs)), (i, j)), shape=(n, len(values))), values


def row(M, i):
    a, b = M.indptr[i], M.indptr[i + 1]
    return M.indices[a:b], M.data[a:b]


def name_script(name):
    """the script an artist's name is written in: latin, latin+ (with accents), japanese, hangul, han, cyr, ..."""
    seen = set()
    for ch in name or "":
        if not ch.isalpha():
            continue
        word = unicodedata.name(ch, "other").split(" ")[0]
        seen.add({"HIRAGANA": "kana", "KATAKANA": "kana", "CJK": "han", "CYRILLIC": "cyr"}.get(word, word.lower())
                 if not (word == "LATIN" and ord(ch) > 127) else "latin+")
    for script, label in (("kana", "japanese"), ("hangul", "hangul"), ("cyr", "cyr"), ("han", "han")):
        if script in seen:
            return label
    rest = sorted(seen - {"latin", "latin+"})
    return rest[0] if rest else "latin+" if "latin+" in seen else "latin" if seen else "none"


class KG:
    """One split's knowledge graph and artist facts as matrices. Rows 0..n-1 = the artists played in 2024 (by MBID);
    the artist graph has more nodes after them (KG artists nobody in our sample played)."""

    def __init__(self, root, split, co_credits=True):
        I, ok = f"{root}/data/inputs", OK_COLUMN[split]
        self.con = con = rd._con()
        con.execute(f"""CREATE TABLE pool AS SELECT p.artist AS id, row_number() OVER (ORDER BY p.artist) - 1 AS i,
                        coalesce(t.name, p.name) AS name, p.listeners_2024, p.popularity_class = 'cold' AS cold,
                        t.type, t.area, t.begin_year, t.genres
                        FROM read_parquet('{I}/artist_popularity_2024.parquet') p
                        LEFT JOIN read_parquet('{I}/kg/artist_attributes.parquet') t USING (artist)""")
        P = con.execute("SELECT * FROM pool ORDER BY i").fetchnumpy()
        self.ids = [str(x) for x in P["id"]]
        self.index = {a: i for i, a in enumerate(self.ids)}
        self.n = n = len(self.ids)
        self.listeners = np.maximum(np.ma.filled(P["listeners_2024"], 1).astype(float), 1.0)
        self.cold = np.ma.filled(P["cold"], False).astype(bool)
        text = {c: [None if m else str(x) for x, m in zip(P[c], np.ma.getmaskarray(P[c]))]
                for c in ("name", "type", "area", "genres")}
        self.year = [0 if m else int(y) for y, m in zip(P["begin_year"], np.ma.getmaskarray(P["begin_year"]))]
        self.name, self.type, self.area = text["name"], text["type"], text["area"]
        self.genres = [[g for g in (x or "").split("|") if g] for x in text["genres"]]

        # artist - artist: the strongest relation of each pair, with its phrase (for the texts). Stored in both directions.
        weight = "CASE rel " + " ".join(f"WHEN '{r}' THEN {w}" for r, w in RELATION_WEIGHT.items()) + " END"
        con.execute(f"""CREATE TABLE edge AS SELECT src, dst, phrase, w FROM (
                          SELECT *, row_number() OVER (PARTITION BY src, dst ORDER BY w DESC, phrase) AS r FROM (
                            SELECT src, dst, phrase, ({weight})::DOUBLE AS w
                            FROM read_parquet('{I}/kg/edges_artist/*.parquet')
                            WHERE {ok} AND ({bool(co_credits)} OR rel <> 'co_credited'))) WHERE r = 1""")
        con.execute(f"""CREATE TABLE node AS SELECT id, i FROM pool UNION ALL
                        SELECT id, {n} + row_number() OVER (ORDER BY id) - 1 FROM (
                          SELECT src AS id FROM edge UNION SELECT dst FROM edge EXCEPT SELECT id FROM pool)""")
        m = con.execute("SELECT count(*) FROM node").fetchone()[0]
        e = con.execute("""SELECT a.i AS src, b.i AS dst, e.w, e.phrase FROM edge e JOIN node a ON a.id = e.src
                           JOIN node b ON b.id = e.dst ORDER BY 1, 2""").fetchnumpy()
        start = np.concatenate([[0], np.cumsum(np.bincount(e["src"], minlength=m))])
        self.phrases, self.phrase = np.unique(e["phrase"].astype(str), return_inverse=True)   # in the order of graph.data
        self.graph = sp.csr_matrix((e["w"], e["dst"], start), shape=(m, m))
        self.edges = self.graph[:n].tocsr()                             # rows: played artists only
        self.pool_edges = self.edges[:, :n].tocsr()                     # both ends played artists
        self.degree = np.maximum(np.bincount(self.edges.indices, minlength=m), 1)    # played artists linked to each node
        self.node_name = dict(con.execute(f"""SELECT n.i, k.name FROM node n JOIN read_parquet('{I}/kg/nodes/*.parquet') k
                                              ON k.id = n.id AND k.kind = 'artist' WHERE n.i >= {n}""").fetchall())

        # artist - label
        pairs = con.execute(f"""SELECT DISTINCT p.i, e.label FROM read_parquet('{I}/kg/edges_label/*.parquet') e
                                JOIN pool p ON p.id = e.artist WHERE e.{ok}""").fetchall()
        L, labels = one_hot(pairs, n)
        size = np.asarray(L.sum(axis=0)).ravel()
        keep = np.where((size >= LABEL_SIZE[0]) & (size <= LABEL_SIZE[1]))[0]
        self.labels, self.label_size = L[:, keep].tocsr(), size[keep]
        names = dict(con.execute(f"SELECT label, name FROM read_parquet('{I}/kg/labels.parquet')").fetchall())
        self.label_name = [names.get(labels[j]) or "(label name unknown)" for j in keep]
        self.by_label = self.labels.T.tocsr()                           # label -> its artists

        facts = {"genre": [(i, g) for i, x in enumerate(self.genres) for g in x],
                 "area": [(i, a) for i, a in enumerate(self.area) if a],
                 "era": [(i, ("born" if t == "Person" else "formed") + f" {y // 10 * 10}s")
                         for i, (t, y) in enumerate(zip(self.type, self.year)) if 1850 <= y <= 2025],
                 "script": [(i, name_script(x)) for i, x in enumerate(self.name)],
                 "type": [(i, t) for i, t in enumerate(self.type) if t]}
        self.facts = {k: one_hot(v, n) for k, v in facts.items()}       # kind -> (artists x values, value names)
        self.value_index = {k: {v: j for j, v in enumerate(values)} for k, (_, values) in self.facts.items()}
        self.shares = {k: self._shares(F) for k, (F, _) in self.facts.items()}

    def _shares(self, F):
        """how the values of one kind are distributed in three places around each artist (rows sum to 1):
        own facts, artists linked to it, label mates (each label counts 1 / size, the artist itself does not count)"""
        by_label = self.labels @ sp.diags(1.0 / self.label_size)
        mates = by_label @ (self.labels.T @ F) - sp.diags(np.asarray(by_label.sum(axis=1)).ravel()) @ F
        mates = mates.tocsr()
        mates.data = np.maximum(mates.data, 0.0)
        mates.data[mates.data < 1e-12] = 0.0
        mates.eliminate_zeros()
        return {"own": scale_rows(F), "nb": scale_rows(self.pool_edges @ F), "lab": scale_rows(mates)}


class Listeners:
    """The questions' listeners as rows: weights and plays of every artist they played in 2024."""

    def __init__(self, root, kg, qs, niche=NICHE):
        kg.con.execute("CREATE OR REPLACE TABLE who (k BIGINT, user_id BIGINT)")
        kg.con.executemany("INSERT INTO who VALUES (?, ?)", [(k, int(q["user_id"])) for k, q in enumerate(qs)])
        h = kg.con.execute(f"""SELECT w.k, p.i, h.plays_2024::DOUBLE AS plays
                               FROM read_parquet('{root}/data/inputs/user_history_2024/*.parquet') h
                               JOIN who w USING (user_id) JOIN pool p ON p.id = h.artist""").fetchnumpy()
        shape = (len(qs), kg.n)
        self.plays = sp.csr_matrix((h["plays"], (h["k"], h["i"])), shape=shape)
        flat = sp.csr_matrix((np.log2(1.0 + h["plays"]), (h["k"], h["i"])), shape=shape)
        self.weight = scale_rows(flat @ sp.diags(kg.listeners ** -niche), np.asarray(flat.sum(axis=1)).ravel())
        self.candidates = np.array([[kg.index[c] for c in q["candidates"]] for q in qs])
        # where the listener's weight goes: middle artists (1 / degree) and labels (1 / size)
        self.via_artist = (self.weight @ kg.edges @ sp.diags(1.0 / kg.degree)).tocsr()
        self.via_label = (self.weight @ kg.labels @ sp.diags(1.0 / kg.label_size)).tocsr()
        # log over-representation of every value: questions x values
        self.log_lift, self.share = {}, {}
        for kind, (F, _) in kg.facts.items():
            known = (np.diff(F.indptr) > 0).astype(float)
            base = (np.asarray(F[kg.cold].sum(axis=0)).ravel() + 1.0) / (known[kg.cold].sum() + 1.0)
            total = (self.weight @ known)[:, None]
            got = (self.weight @ F).toarray()
            self.log_lift[kind] = np.log((got + KAPPA) / (total * base + KAPPA))
            self.share[kind] = got / np.maximum(total, 1e-12)


def features(kg, ls):
    """questions x 100 candidates x FEATURES"""
    X = np.zeros(ls.candidates.shape + (len(FEATURES),))
    for k, c in enumerate(ls.candidates):
        X[k, :, 0] = (kg.pool_edges[c] @ ls.weight[k].T).toarray().ravel()
        X[k, :, 1] = (kg.edges[c] @ ls.via_artist[k].T).toarray().ravel()
        X[k, :, 2] = (kg.labels[c] @ ls.via_label[k].T).toarray().ravel()
        for f, name in enumerate(FEATURES[3:], 3):
            kind, src = name.split("_")
            X[k, :, f] = kg.shares[kind][src][c] @ ls.log_lift[kind][k]
    return X


# ---------------------------------------------------------------- the evidence in words
def lift_text(log_lift):
    """(xN): the value is about N times as common among the listener's artists as among cold artists. Nothing when it is
    about as common, or too rare to tell"""
    lift = float(np.exp(log_lift))
    if 1 / TYPICAL < lift < TYPICAL:
        return ""
    return f" (x{lift:.0f})" if lift >= TYPICAL or lift < 0.05 else f" (x{lift:.1f})"


def own_text(kg, ls, k, c):
    """'group, Osaka (x6), formed 2012 | genres: post-rock (x12), pop (x0.3)'"""
    def lift(kind, value):
        return lift_text(ls.log_lift[kind][k][kg.value_index[kind][value]])
    head = [kg.type[c].lower()] if kg.type[c] else []
    if kg.area[c]:
        head.append(kg.area[c] + lift("area", kg.area[c]))
    if 1850 <= kg.year[c] <= 2025:
        head.append(("born" if kg.type[c] == "Person" else "formed") + f" {kg.year[c]}")
    parts = [", ".join(head)] if head else []
    if kg.genres[c]:
        parts.append("genres: " + ", ".join(g + lift("genre", g) for g in kg.genres[c]))
    return " | ".join(parts)


def around_text(kg, ls, k, c):
    """the 3 most common genres and the most common area of the artists linked to the candidate and of its label mates"""
    out = []
    for kind, top in (("genre", 3), ("area", 1)):
        share, places = {}, [p for p in (row(kg.shares[kind][src], c) for src in ("nb", "lab")) if len(p[0])]
        for v, s in (x for p in places for x in zip(*p)):
            share[v] = share.get(v, 0.0) + s / len(places)
        common = sorted(share, key=lambda v: (-round(share[v], 9), v))[:top]
        out += [kg.facts[kind][1][v] + lift_text(ls.log_lift[kind][k][v]) for v in common]
    return ", ".join(out)


def links_text(kg, ls, k, c, weight, plays, via_artist, via_label):
    """the candidate's strongest links to artists the listener plays; weight ... via_label are the listener's dense rows"""
    def artist(i):
        return (kg.name[i] if i < kg.n else kg.node_name.get(i)) or "(name unknown)"

    def played(i):
        return f"{artist(i)} [{plays[i]:.0f}]"

    def phrase(src, dst):
        a = kg.graph.indptr[src]
        return kg.phrases[kg.phrase[a + np.searchsorted(row(kg.graph, src)[0], dst)]]

    near, w = row(kg.graph, c)
    in_pool = near < kg.n
    out, shown = [], set()
    direct = np.where(in_pool, w * weight[np.where(in_pool, near, 0)], 0.0)
    for j in sorted(np.where(direct > 0)[0], key=lambda j: (-direct[j], near[j]))[:MAX_LINKS["direct"]]:
        out.append(f"{phrase(c, near[j])} {played(near[j])}")
        shown.add(near[j])
    middle = np.where(direct > 0, 0.0, w * via_artist[near])          # a middle artist the listener plays is a direct link
    for j in sorted(np.where(middle > 0)[0], key=lambda j: (-middle[j], near[j]))[:MAX_LINKS["artist"]]:
        m = near[j]
        ends, ew = row(kg.graph, m)
        ends, ew = ends[ends < kg.n], ew[ends < kg.n]
        a = ends[np.argmax(ew * weight[ends])]                        # its strongest end among the listener's artists
        if a not in shown:
            out.append(f"{phrase(c, m)} {artist(m)} ({phrase(m, a)} {played(a)})")
    on, _ = row(kg.labels, c)
    for b in sorted((x for x in on if via_label[x] > 0), key=lambda x: (-via_label[x], x))[:MAX_LINKS["label"]]:
        mates = row(kg.by_label, b)[0]
        mates = mates[weight[mates] > 0]
        mates = mates[np.argsort(-weight[mates], kind="stable")]
        more = f" and {len(mates) - 2} more" if len(mates) > 2 else ""
        out.append(f'on label "{kg.label_name[b]}" ({kg.label_size[b]:.0f} artists) with '
                   + ", ".join(played(i) for i in mates[:2]) + more)
    return "; ".join(out[:MAX_LINKS_ALL])


def taste_text(kg, ls, k):
    """what is over-represented among the listener's artists, most telling first: 'genres: shoegaze 9% (x14), ...'"""
    out = []
    for kind, label, top in (("genre", "genres", 8), ("area", "places", 4), ("era", "decades", 2),
                             ("script", "names written in", 2)):
        share, L, values = ls.share[kind][k], ls.log_lift[kind][k], kg.facts[kind][1]
        best = [v for v in np.where((np.exp(L) >= TYPICAL) & (share >= 0.02))[0] if not values[v].startswith("latin")]
        best = sorted(best, key=lambda v: (-share[v] * L[v], v))[:top]
        if best:
            out.append(f"- {label}: " + ", ".join(f"{values[v]} {100 * share[v]:.0f}%{lift_text(L[v])}" for v in best))
    return "\n".join(out)


# ---------------------------------------------------------------- scoring
def load_meta(root):
    path = f"{root}/reports/kg_match_tuning_val.json"
    if not os.path.exists(path):
        sys.exit(f"{path} is missing: run python scripts/kg_match_tune.py first")
    with open(path, encoding="utf-8") as f:
        meta = json.load(f)
    if meta["features"] != FEATURES:
        sys.exit("the saved models were trained with other features: rerun python scripts/kg_match_tune.py")
    return meta


def score(root, split, qs, X):
    """model score of every candidate. val: the fold model that never saw the question; test: the model of all of val"""
    import lightgbm as lgb
    which = np.array([f"fold{fold_of(q['qid'])}" if split == "val" else "final" for q in qs])
    S = np.zeros(X.shape[:2])
    for w in sorted(set(which)):
        with open(model_path(root, w), encoding="utf-8") as f:   # text mode: git may have changed the line endings
            model = lgb.Booster(model_str=f.read())
        S[which == w] = model.predict(X[which == w].reshape(-1, X.shape[2])).reshape(-1, X.shape[1])
    return S


def rank_order(q, s):
    """candidate positions by score, ties by md5(candidate || qid) as in kg_only_rank.py"""
    return sorted(range(len(s)), key=lambda j: (-s[j], hashlib.md5((q["candidates"][j] + q["qid"]).encode()).hexdigest()))


def chances(s, temperature):
    e = np.exp((s - s.max()) / temperature)
    return e / e.sum()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=".")
    ap.add_argument("--split", required=True, choices=["val", "test"])
    args = ap.parse_args()
    R, t0 = args.root, time.time()
    meta = load_meta(R)
    qs = rd.load_questions(R, args.split)
    kg = KG(R, args.split)
    ls = Listeners(R, kg, qs)
    S = score(R, args.split, qs, features(kg, ls))
    print(f"{len(qs)} {args.split} questions scored ({time.time() - t0:.0f} s)", flush=True)

    out = {c: [] for c in ("qid", "candidate", "rank", "score", "p", "own", "links", "around")}
    taste, rankings = [], []
    for k, q in enumerate(qs):
        order, p = rank_order(q, S[k]), chances(S[k], meta["temperature"])
        dense = [M[k].toarray().ravel() for M in (ls.weight, ls.plays, ls.via_artist, ls.via_label)]
        for r, j in enumerate(order, 1):
            c = ls.candidates[k, j]
            texts = ((own_text(kg, ls, k, c), links_text(kg, ls, k, c, *dense), around_text(kg, ls, k, c))
                     if r <= N_FACTS else (None, None, None))
            for col, v in zip(out, (q["qid"], q["candidates"][j], r, S[k, j], p[j], *texts)):
                out[col].append(v)
        taste.append(taste_text(kg, ls, k))
        rankings.append({"qid": q["qid"], "ranking": [q["candidates"][j] for j in order[:10]]})
    os.makedirs(f"{R}/data/processed", exist_ok=True)
    os.makedirs(f"{R}/outputs/predictions", exist_ok=True)
    out.update(rank=pa.array(out["rank"], pa.int16()), score=pa.array(out["score"], pa.float32()),
               p=pa.array(out["p"], pa.float32()))
    pq.write_table(pa.table(out), f"{R}/data/processed/kg_match_{args.split}.parquet", compression="zstd")
    pq.write_table(pa.table({"qid": [q["qid"] for q in qs], "taste": taste}),
                   f"{R}/data/processed/kg_match_taste_{args.split}.parquet", compression="zstd")
    pred = f"{R}/outputs/predictions/kg_match_{args.split}.jsonl"
    with open(pred, "w", encoding="utf-8") as f:
        for r in sorted(rankings, key=lambda r: r["qid"]):
            f.write(json.dumps(r) + "\n")
    print(f"-> data/processed/kg_match_{args.split}.parquet, kg_match_taste_{args.split}.parquet, {pred} "
          f"({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
