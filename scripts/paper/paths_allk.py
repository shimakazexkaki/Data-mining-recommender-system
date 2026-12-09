"""KG-only on validation with more or fewer paths per candidate, and with uniform relation weights.

The path search is the one of scripts/kg04_find_paths.py (strict mode, validation cut, hubs: > 50 artist neighbours or
> 500 label artists), copied here so that every path is kept with its parts (relations, plays of the start artist,
size of the middle node) instead of only the best 3. Then, for each setting:
  score of a path = hop bonus (direct x2) x relation weights x 1 / log2(2 + middle size) x log2(1 + plays)
  diversity as in kg04 (one path per middle node, then one per start artist), best k paths, KG-only = their sum
Check: hand-set weights with k = 3 must give the committed outputs/predictions/kg_only_val.jsonl.
Usage, from the repository root: python -X utf8 scripts/paper/paths_allk.py
Writes reports/paper/paths_allk_val.md. DuckDB may spill to the system temp folder; nothing is written to data/.
"""
import hashlib
import os
import tempfile

import duckdb

from common import ROOT, answers, hits, predictions, questions, write

KG, INP = f"{ROOT}/data/inputs/kg", f"{ROOT}/data/inputs"
D_ARTIST, D_LABEL, OK = 50, 500, "ok_strict_val"
HAND = {"member_of": 1.0, "collaboration": 0.9, "co_credited": 0.8, "released_on": 0.6, "label_relation": 0.6}
SCHEMES = {"hand-set (paper)": (HAND, 0.3), "uniform": ({}, 1.0), "uniform, label paths 0.6": ({"released_on": 0.6, "label_relation": 0.6}, 1.0)}

con = duckdb.connect()
con.execute("SET enable_progress_bar=false; SET memory_limit='5GB'; SET threads=2; SET preserve_insertion_order=false; "
            f"SET temp_directory='{os.path.join(tempfile.gettempdir(), 'duckdb_allk')}'".replace("\\", "/"))
con.execute(f"CREATE TABLE ea AS SELECT src, dst, rel, phrase FROM read_parquet('{KG}/edges_artist/*.parquet') WHERE {OK}")
con.execute("CREATE TABLE deg AS SELECT src AS artist, count(DISTINCT dst) AS deg FROM ea GROUP BY 1")
con.execute(f"CREATE TABLE el AS SELECT artist, label, phrase, rel FROM read_parquet('{KG}/edges_label/*.parquet') WHERE {OK}")
con.execute("CREATE TABLE lsize AS SELECT label, count(DISTINCT artist) AS size FROM el GROUP BY 1")
con.execute(f"""CREATE TABLE qc AS SELECT qid, user_id, unnest(candidates) AS cand FROM read_json('{INP}/questions_val.jsonl',
                columns={{'qid': 'VARCHAR', 'split': 'VARCHAR', 'user_id': 'BIGINT', 'candidates': 'VARCHAR[]', 'seed': 'INTEGER'}})""")
con.execute(f"""CREATE TABLE liked AS SELECT h.user_id, h.artist AS l, h.plays_2024 AS plays
                FROM read_parquet('{INP}/user_history_2024/*.parquet') h WHERE h.plays_2024 >= 5
                AND h.user_id IN (SELECT DISTINCT user_id FROM qc)""")
con.execute("""CREATE TABLE p (qid VARCHAR, cand VARCHAR, l VARCHAR, mid VARCHAR, via VARCHAR, rel1 VARCHAR, ph1 VARCHAR,
               rel2 VARCHAR, ph2 VARCHAR, size DOUBLE, plays DOUBLE)""")
qids = [r[0] for r in con.execute("SELECT DISTINCT qid FROM qc ORDER BY qid").fetchall()]
for b in range(0, len(qids), 800):
    lo, hi = qids[b], qids[min(b + 800, len(qids)) - 1]
    con.execute(f"CREATE OR REPLACE TEMP TABLE q AS SELECT * FROM qc WHERE qid BETWEEN '{lo}' AND '{hi}'")
    con.execute("""INSERT INTO p SELECT q.qid, q.cand, e.dst, NULL, 'direct', e.rel, e.phrase, NULL, NULL, NULL, lk.plays
                   FROM q JOIN ea e ON e.src = q.cand JOIN liked lk ON lk.user_id = q.user_id AND lk.l = e.dst""")
    con.execute(f"""INSERT INTO p SELECT q.qid, q.cand, e2.dst, e1.dst, 'artist', e1.rel, e1.phrase, e2.rel, e2.phrase, d.deg, lk.plays
                   FROM q JOIN ea e1 ON e1.src = q.cand JOIN deg d ON d.artist = e1.dst AND d.deg <= {D_ARTIST}
                   JOIN ea e2 ON e2.src = e1.dst AND e2.dst <> q.cand
                   JOIN liked lk ON lk.user_id = q.user_id AND lk.l = e2.dst
                   WHERE NOT EXISTS (SELECT 1 FROM liked x WHERE x.user_id = q.user_id AND x.l = e1.dst)""")
    con.execute(f"""INSERT INTO p SELECT q.qid, q.cand, e2.artist, e1.label, 'label', e1.rel, e1.phrase, e2.rel, e2.phrase, s.size, lk.plays
                   FROM q JOIN el e1 ON e1.artist = q.cand JOIN lsize s ON s.label = e1.label AND s.size <= {D_LABEL}
                   JOIN el e2 ON e2.label = e1.label AND e2.artist <> q.cand
                   JOIN liked lk ON lk.user_id = q.user_id AND lk.l = e2.artist""")
n_paths = con.execute("SELECT count(*), count(DISTINCT qid || cand) FROM p").fetchone()
print(f"{n_paths[0]:,} paths for {n_paths[1]:,} pairs", flush=True)

qs, ans = questions("val"), answers("val")
qlist = sorted(qs)
TIE = "rel1, coalesce(rel2, ''), ph1, coalesce(ph2, '')"


def w(col, table, default):
    if not table:
        return str(default)
    return "CASE " + col + " " + " ".join(f"WHEN '{r}' THEN {x}" for r, x in table.items()) + f" ELSE {default} END"


def kg_only(scheme, k):
    table, default = SCHEMES[scheme]
    score = (f"CASE via WHEN 'direct' THEN 2.0 * ({w('rel1', table, default)}) * log2(1 + plays) "
             f"ELSE ({w('rel1', table, default)}) * ({w('rel2', table, default)}) / log2(2 + size) * log2(1 + plays) END")
    limit = f"QUALIFY path_rank <= {k}" if k else ""
    rows = con.execute(f"""
        WITH a AS (SELECT *, {score} AS score FROM p),
        b AS (SELECT * FROM a QUALIFY row_number() OVER (PARTITION BY qid, cand, coalesce(mid, 'direct:' || l) ORDER BY score DESC, l, {TIE}) = 1),
        c AS (SELECT * FROM b QUALIFY row_number() OVER (PARTITION BY qid, cand, l ORDER BY score DESC, coalesce(mid, ''), {TIE}) = 1),
        d AS (SELECT *, row_number() OVER (PARTITION BY qid, cand ORDER BY score DESC, l, coalesce(mid, ''), {TIE}) AS path_rank FROM c {limit})
        SELECT qid, cand, sum(round(score, 4)) FROM d GROUP BY 1, 2""").fetchall()
    s = {(q, c): x for q, c, x in rows}
    pred = {q: sorted(qs[q]["candidates"], key=lambda c: (-s.get((q, c), 0.0), hashlib.md5((c + q).encode()).hexdigest()))[:10]
            for q in qlist}
    return pred


lines = ["# KG-only on validation: paths per candidate and relation weights", "",
         f"{n_paths[0]:,} paths (after the hub filter) for {n_paths[1]:,} of {100 * len(qlist):,} question-candidate pairs.", "",
         "| relation weights | paths kept per candidate | HR@10 |", "|---|---|---|"]
committed = predictions("kg_only", "val")
for scheme in SCHEMES:
    for k in (1, 2, 3, 5, 10, None):
        if scheme != "hand-set (paper)" and k not in (3, None):
            continue
        pred = kg_only(scheme, k)
        hr = sum(hits(pred, ans, qlist)) / len(qlist)
        note = ""
        if scheme == "hand-set (paper)" and k == 3:
            same = sum(pred[q] == committed[q] for q in qlist)
            note = f" (same top ten as the committed kg_only_val: {same}/{len(qlist)})"
        lines.append(f"| {scheme} | {k or 'all'} | {hr:.3f}{note} |")
        print(lines[-1], flush=True)
write("paths_allk_val.md", "\n".join(lines))
