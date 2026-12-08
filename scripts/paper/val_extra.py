"""Validation-only analyses for the report revision. Reads answers_val and the 2025H1 plays; nothing of test.

1. reasons     which KG reason the answer carries, for CF+KG's cross-validated hits and the answers it gains or loses vs B4
2. threshold   the >= 5-play positive: methods on answers with 5-9, 10-19 and >= 20 plays in 2025H1
3. B4 tuning   the 62 B4 settings chosen on the 2,743 questions outside the first 1,000, then scored on the first 1,000
4. matching    how many cold artists each negative bucket (exact listeners x plays quartile) holds
The pool-size check is pool.py.
Usage, from the repository root: python -X utf8 scripts/paper/val_extra.py
Writes reports/paper/val_extra.md. The hits of the 62 B4 settings are cached in work/paper_cache/ (about 4 minutes to build).
"""
import hashlib
import json
import os
import re
import time

import duckdb

from common import CACHE, ROOT, answers, fmt_ci, hits, paired_ci, predictions, questions, write

S = "val"
I = f"{ROOT}/data/inputs"
METHODS = {"KG-only": "kg_only", "KG match": "kg_match", "B4": "b4", "CF+KG": "cf_kg_ltr_clean_kg_match",
           "no undated": "cf_kg_ltr_clean_kg_match_no_undated"}
RATIO = re.compile(r"\(x([\d.]+)\)")
con = duckdb.connect()
qs, ans = questions(S), answers(S)
qids = sorted(qs)
# the project's 1,000 "dev" questions: the first 1,000 in md5("dev|" + qid) order (rank_data.select_questions)
DEV = set(sorted(qids, key=lambda q: hashlib.md5(f"dev|{q}".encode()).hexdigest())[:1000])
H = {m: dict(zip(qids, hits(predictions(stem, S), ans, qids))) for m, stem in METHODS.items()}
lines = ["# Validation analyses for the report revision (3,743 questions; learned rankers cross-validated)", ""]


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def row(sel, cols=("KG-only", "KG match", "B4", "CF+KG", "no undated")):
    return " | ".join(f"{mean([H[m][q] for q in sel]):.3f}" for m in cols)


def gaps(sel):
    return " | ".join(fmt_ci(*paired_ci([H[m][q] for q in sel], [H["B4"][q] for q in sel])) for m in ("CF+KG", "no undated"))


# ---------------------------------------------------------------- 1. reasons
ev = {(q, c): (own, links, around) for q, c, own, links, around in con.execute(
    f"SELECT qid, candidate, own, links, around FROM read_parquet('{ROOT}/data/processed/kg_match_{S}.parquet') "
    "WHERE own IS NOT NULL").fetchall()}
path = {r[0] for r in con.execute(
    f"SELECT DISTINCT qid || '|' || candidate FROM read_parquet('{I}/kg_paths_{S}.parquet')").fetchall()}


def reason(q):
    a = ans[q]["positive"]
    own, links, around = ev.get((q, a), (None, None, None))
    fact = any(float(x) >= 1.5 for t in (own, around) for x in RATIO.findall(t or ""))
    return f"{q}|{a}" in path, bool(links), fact, (q, a) in ev


groups = {
    "CF+KG hits": [q for q in qids if H["CF+KG"][q]],
    "gained vs B4": [q for q in qids if H["CF+KG"][q] and not H["B4"][q]],
    "lost vs B4": [q for q in qids if H["B4"][q] and not H["CF+KG"][q]],
    "no-undated hits": [q for q in qids if H["no undated"][q]],
    "no-undated gained vs B4": [q for q in qids if H["no undated"][q] and not H["B4"][q]],
    "no-undated lost vs B4": [q for q in qids if H["B4"][q] and not H["no undated"][q]],
    "B4 hits": [q for q in qids if H["B4"][q]],
    "all answers": qids,
}
lines += ["## 1. Which KG reason the answer carries", "",
          "path = a stored KG path; link = the evidence text names a KG link to an artist the user played; fact = the text "
          "shows a genre or area >= 1.5x over-represented in the user's profile. Paths and links use the validation-cut KG "
          "(dated); facts are undated. Texts exist for KG match's 40 best candidates (out of fold).", "",
          "| group | n | path | link | path or link (dated) | fact only | any reason | none | no text |",
          "|---|---|---|---|---|---|---|---|---|"]
for name, sel in groups.items():
    r = [reason(q) for q in sel]
    n = len(r)
    pct = lambda k: f"{k} ({100 * k / n:.1f}%)"
    p, lk = sum(x[0] for x in r), sum(x[1] for x in r)
    dated = sum(x[0] or x[1] for x in r)
    fact_only = sum((not (x[0] or x[1])) and x[2] for x in r)
    anyr = sum(x[0] or x[1] or x[2] for x in r)
    lines.append(f"| {name} | {n} | {pct(p)} | {pct(lk)} | {pct(dated)} | {pct(fact_only)} | {pct(anyr)} | "
                 f"{pct(n - anyr)} | {pct(sum(not x[3] for x in r))} |")

# ---------------------------------------------------------------- 2. the >= 5-play threshold
pairs = ",".join(f"({qs[q]['user_id']}, '{ans[q]['positive']}')" for q in qids)
plays = {(u, a): p for u, a, p in con.execute(
    f"""SELECT p.user_id, p.artist, p.plays_2025h1 FROM read_parquet('{ROOT}/data/answer_key/user_artist_periods/*.parquet') p
        JOIN (VALUES {pairs}) v(user_id, artist) USING (user_id, artist)""").fetchall()}
pp = {q: plays[(qs[q]["user_id"], ans[q]["positive"])] for q in qids}
assert min(pp.values()) >= 5
lines += ["", "## 2. The >= 5-play positive: answers by their 2025H1 plays", "",
          "| answer plays in 2025H1 | n | KG-only | KG match | B4 | CF+KG | no undated | CF+KG - B4 | no undated - B4 |",
          "|---|---|---|---|---|---|---|---|---|"]
for name, f in (("5-9", lambda x: x <= 9), ("10-19", lambda x: 10 <= x <= 19), (">= 20", lambda x: x >= 20),
                (">= 10 (a stricter positive)", lambda x: x >= 10)):
    sel = [q for q in qids if f(pp[q])]
    lines.append(f"| {name} | {len(sel):,} | {row(sel)} | {gaps(sel)} |")
srt = sorted(pp.values())
lines.append(f"\nAnswer plays in 2025H1: median {srt[len(srt) // 2]}, quartiles {srt[len(srt) // 4]} / {srt[3 * len(srt) // 4]}")
# first contacts with new cold artists in 2025H1 (users with a validation question): how many plays they get
dist = con.execute(f"""SELECT CASE WHEN p.plays_2025h1 = 1 THEN '1' WHEN p.plays_2025h1 <= 4 THEN '2-4'
                         WHEN p.plays_2025h1 <= 9 THEN '5-9' ELSE '>= 10' END, count(*)
                       FROM read_parquet('{ROOT}/data/answer_key/user_artist_periods/*.parquet') p
                       JOIN read_parquet('{I}/artist_popularity_2024.parquet') a ON a.artist = p.artist AND a.popularity_class = 'cold'
                       WHERE p.plays_lookback = 0 AND p.plays_2024 = 0 AND p.feat_lookback = 0 AND p.feat_2024 = 0
                         AND p.plays_2025h1 >= 1 AND p.user_id IN (SELECT DISTINCT user_id FROM (VALUES {pairs}) v(user_id, artist))
                       GROUP BY 1 ORDER BY 1""").fetchall()
tot = sum(n for _, n in dist)
lines.append("New cold artists first played in 2025H1 by these users, by plays in 2025H1: "
             + ", ".join(f"{k}: {n:,} ({100 * n / tot:.1f}%)" for k, n in dist))

# ---------------------------------------------------------------- 3. B4 tuned without the first 1,000 questions
import b4_cf_rank as b4  # noqa: E402  (common.py puts scripts/ on the path)
qlist = [qs[q] for q in qids]
grid_cache = os.path.join(CACHE, f"b4_grid_{S}.json")   # per-question hits of every setting
if os.path.exists(grid_cache):
    grid = json.load(open(grid_cache, encoding="utf-8"))
else:
    grid, t0 = [], time.time()
    for weight in ("binary", "log"):
        X, users, artists = b4.load_matrix(ROOT, weight)
        sc = b4.Scorer(X, users, artists)
        for alpha in (0.0, 0.5, 1.0, 1.5, 2.0):
            M = b4.gram(X, alpha)
            settings = [("itemknn", beta, None) for beta in (0.0, 0.5, 1.0, 1.5, 2.0)]
            if alpha == 0.0:
                settings += [("userknn", None, k) for k in (20, 50, 100, 200, 500, 0)]
            for algo, beta, k in settings:
                G = b4.g_itemknn(M, X, beta) if algo == "itemknn" else b4.g_userknn(M, X, k)
                h = {q["qid"]: 1.0 if ans[q["qid"]]["positive"] in sc.rank(G, q)[0] else 0.0 for q in qlist}
                grid.append(dict(algo=algo, weight=weight, alpha=alpha if algo == "itemknn" else None, beta=beta, k=k, hits=h))
    print(f"B4 grid: {len(grid)} settings, {time.time() - t0:.0f} s", flush=True)
    os.makedirs(CACHE, exist_ok=True)
    json.dump(grid, open(grid_cache, "w", encoding="utf-8"))
res = [dict(g, all=mean(list(g["hits"].values())), rest=mean([g["hits"][q] for q in qids if q not in DEV]),
            dev=mean([g["hits"][q] for q in DEV])) for g in grid]
key = lambda r: (r["algo"], r["weight"], r["alpha"], r["beta"], r["k"])
best_all = max(res, key=lambda r: r["all"])
best_rest = max(res, key=lambda r: r["rest"])
best_dev = max(res, key=lambda r: r["dev"])
srt = sorted(r["all"] for r in res)
lines += ["", "## 3. B4 settings chosen without the first 1,000 questions", "",
          f"{len(res)} settings. Chosen on all 3,743: {key(best_all)} (all {best_all['all']:.4f}, first 1,000 {best_all['dev']:.4f}).",
          f"Chosen on the other 2,743: {key(best_rest)} (first 1,000: {best_rest['dev']:.4f}).",
          f"Best possible on the first 1,000: {key(best_dev)} ({best_dev['dev']:.4f}).",
          f"All 62 settings on all questions: median {srt[len(srt) // 2]:.4f}, second best {srt[-2]:.4f}, best {srt[-1]:.4f}.",
          "Top 5 on the other 2,743: " + "; ".join(f"{key(r)} rest {r['rest']:.4f} dev {r['dev']:.4f}"
                                                   for r in sorted(res, key=lambda r: -r["rest"])[:5])]

# ---------------------------------------------------------------- 4. matching capacity
b = con.execute(f"""WITH c AS (SELECT listeners_2024 AS l, ntile(4) OVER (PARTITION BY listeners_2024 ORDER BY plays_2024, artist) AS qt
                    FROM read_parquet('{I}/artist_popularity_2024.parquet') WHERE popularity_class = 'cold')
                    SELECT l, qt, count(*) AS n FROM c GROUP BY 1, 2 ORDER BY n, l, qt""").fetchall()
ns = sorted(n for *_, n in b)
lines += ["", "## 4. Negative buckets (exact 2024 listeners x plays quartile among cold artists; quartiles approximated with ntile)", "",
          f"{len(b)} buckets; artists per bucket: min {ns[0]}, median {ns[len(ns) // 2]}, max {ns[-1]}; "
          f"buckets with < 1,000 artists: {sum(n < 1000 for n in ns)}; < 500: {sum(n < 500 for n in ns)}; < 200: {sum(n < 200 for n in ns)}",
          "Smallest buckets: " + ", ".join(f"{l} listeners q{qt}: {n}" for l, qt, n in b[:6])]

write(f"{S}_extra.md", "\n".join(lines))
