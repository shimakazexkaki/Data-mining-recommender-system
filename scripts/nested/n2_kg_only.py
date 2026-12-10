"""n2_kg_only: nested 5-fold cross-validation of the hub thresholds and of KG-only's path settings (README 3.6, items 2-3).
Validation only.

The path search is the one of scripts/paper/paths_allk.py (= kg04_find_paths.py, strict mode, validation cut), run once
with the widest hub thresholds of the grid (artist neighbours <= 300, label size <= 2000) and every path kept with the
size of its middle node. A narrower setting only drops paths whose middle node is larger, so every setting of the grid
is that table filtered. Then, per setting:
  score of a path = hop bonus (direct x2) x relation weights x 1 / log2(2 + middle size) x log2(1 + plays)
  diversity as in kg04 (one path per middle node, then one per start artist), best k paths, KG-only = their sum,
  candidates ranked by it, ties by md5(candidate || qid).
Item 2 chooses the hub thresholds (15) with the current KG-only (hand-set weights, 3 paths) by NDCG@10, ties: smaller
label limit, then smaller artist limit (the rule of kg06_tune_on_validation.py). Item 3 then chooses, with the hub
thresholds of that fold, the number of paths (1, 2, 3, 5, 10, all) and the relation weights (3 schemes) by NDCG@10.

Checks: every hub setting must give the HR@10 / NDCG@10 in reports/kg_tuning_strict.json, and the current setting the
committed KG-only validation HR@10 0.346.
Writes reports/nested/hub_val.md, kg_only_val.md (+ .json); caches work/nested_cache/paths_val_a300_l2000.parquet and
the per-question results.
usage: python -X utf8 scripts/nested/n2_kg_only.py [--quick] [--memory 5GB] [--threads 2]
"""
import argparse
import json
import os
import tempfile

import duckdb
import numpy as np

import common as C

KG, INP = f"{C.ROOT}/data/inputs/kg", f"{C.ROOT}/data/inputs"
OK = "ok_strict_val"
MAX_ARTIST, MAX_LABEL = 300, 2000
HUBS = [(a, l) for a in (50, 100, 300) for l in (50, 100, 200, 500, 2000)]
HAND = {"member_of": 1.0, "collaboration": 0.9, "co_credited": 0.8, "released_on": 0.6, "label_relation": 0.6}
SCHEMES = {"hand-set": (HAND, 0.3), "uniform": ({}, 1.0), "uniform, label paths 0.6": ({"released_on": 0.6, "label_relation": 0.6}, 1.0)}
KS = [1, 2, 3, 5, 10, None]
CURRENT_HUB, CURRENT_KG = (50, 500), ("hand-set", 3)
TIE = "rel1, coalesce(rel2, ''), ph1, coalesce(ph2, '')"


def connect(memory, threads):
    con = duckdb.connect()
    tmp = os.path.join(tempfile.gettempdir(), "duckdb_nested").replace("\\", "/")
    con.execute(f"SET enable_progress_bar=false; SET memory_limit='{memory}'; SET threads={threads}; "
                f"SET preserve_insertion_order=false; SET temp_directory='{tmp}'")
    con.execute(f"""CREATE TABLE qc AS SELECT qid, user_id, unnest(candidates) AS cand FROM read_json('{INP}/questions_val.jsonl',
                    columns={{'qid': 'VARCHAR', 'split': 'VARCHAR', 'user_id': 'BIGINT', 'candidates': 'VARCHAR[]', 'seed': 'INTEGER'}})""")
    return con


def build_paths(con, path):
    """every path of paths_allk.py with the widest hub thresholds of the grid (cached)"""
    if os.path.exists(path):
        con.execute(f"CREATE TABLE p AS SELECT * FROM read_parquet('{path}')")
        return
    con.execute(f"CREATE TABLE ea AS SELECT src, dst, rel, phrase FROM read_parquet('{KG}/edges_artist/*.parquet') WHERE {OK}")
    con.execute("CREATE TABLE deg AS SELECT src AS artist, count(DISTINCT dst) AS deg FROM ea GROUP BY 1")
    con.execute(f"CREATE TABLE el AS SELECT artist, label, phrase, rel FROM read_parquet('{KG}/edges_label/*.parquet') WHERE {OK}")
    con.execute("CREATE TABLE lsize AS SELECT label, count(DISTINCT artist) AS size FROM el GROUP BY 1")
    con.execute(f"""CREATE TABLE liked AS SELECT h.user_id, h.artist AS l, h.plays_2024 AS plays
                    FROM read_parquet('{INP}/user_history_2024/*.parquet') h WHERE h.plays_2024 >= 5
                    AND h.user_id IN (SELECT DISTINCT user_id FROM qc)""")
    con.execute("""CREATE TABLE p (qid VARCHAR, cand VARCHAR, l VARCHAR, mid VARCHAR, via VARCHAR, rel1 VARCHAR, ph1 VARCHAR,
                   rel2 VARCHAR, ph2 VARCHAR, size DOUBLE, plays DOUBLE)""")
    qids = [r[0] for r in con.execute("SELECT DISTINCT qid FROM qc ORDER BY qid").fetchall()]
    for b in range(0, len(qids), 400):
        lo, hi = qids[b], qids[min(b + 400, len(qids)) - 1]
        con.execute(f"CREATE OR REPLACE TEMP TABLE q AS SELECT * FROM qc WHERE qid BETWEEN '{lo}' AND '{hi}'")
        con.execute("""INSERT INTO p SELECT q.qid, q.cand, e.dst, NULL, 'direct', e.rel, e.phrase, NULL, NULL, NULL, lk.plays
                       FROM q JOIN ea e ON e.src = q.cand JOIN liked lk ON lk.user_id = q.user_id AND lk.l = e.dst""")
        con.execute(f"""INSERT INTO p SELECT q.qid, q.cand, e2.dst, e1.dst, 'artist', e1.rel, e1.phrase, e2.rel, e2.phrase, d.deg, lk.plays
                       FROM q JOIN ea e1 ON e1.src = q.cand JOIN deg d ON d.artist = e1.dst AND d.deg <= {MAX_ARTIST}
                       JOIN ea e2 ON e2.src = e1.dst AND e2.dst <> q.cand
                       JOIN liked lk ON lk.user_id = q.user_id AND lk.l = e2.dst
                       WHERE NOT EXISTS (SELECT 1 FROM liked x WHERE x.user_id = q.user_id AND x.l = e1.dst)""")
        con.execute(f"""INSERT INTO p SELECT q.qid, q.cand, e2.artist, e1.label, 'label', e1.rel, e1.phrase, e2.rel, e2.phrase, s.size, lk.plays
                       FROM q JOIN el e1 ON e1.artist = q.cand JOIN lsize s ON s.label = e1.label AND s.size <= {MAX_LABEL}
                       JOIN el e2 ON e2.label = e1.label AND e2.artist <> q.cand
                       JOIN liked lk ON lk.user_id = q.user_id AND lk.l = e2.artist""")
        C.log(f"paths: questions {b + 1}-{min(b + 400, len(qids))} of {len(qids)}")
    con.execute(f"COPY p TO '{path}' (FORMAT parquet)")


def w(col, table, default):
    if not table:
        return str(default)
    return "CASE " + col + " " + " ".join(f"WHEN '{r}' THEN {x}" for r, x in table.items()) + f" ELSE {default} END"


def kept_paths(con, da, dl, scheme, k):
    """the rows kg04_find_paths.py writes for these settings, from the cached widest path table p:
    (qid, candidate, path_rank, via, start_artist, mid, rel1, rel2, score, n_paths_all), in the file's order"""
    table, default = SCHEMES[scheme]
    score = (f"CASE via WHEN 'direct' THEN 2.0 * ({w('rel1', table, default)}) * log2(1 + plays) "
             f"ELSE ({w('rel1', table, default)}) * ({w('rel2', table, default)}) / log2(2 + size) * log2(1 + plays) END")
    return con.execute(f"""
        WITH a AS (SELECT *, {score} AS score, count(*) OVER (PARTITION BY qid, cand) AS n_paths_all FROM p
                   WHERE via = 'direct' OR (via = 'artist' AND size <= {da}) OR (via = 'label' AND size <= {dl})),
        b AS (SELECT * FROM a QUALIFY row_number() OVER (PARTITION BY qid, cand, coalesce(mid, 'direct:' || l) ORDER BY score DESC, l, {TIE}) = 1),
        c AS (SELECT * FROM b QUALIFY row_number() OVER (PARTITION BY qid, cand, l ORDER BY score DESC, coalesce(mid, ''), {TIE}) = 1),
        d AS (SELECT *, row_number() OVER (PARTITION BY qid, cand ORDER BY score DESC, l, coalesce(mid, ''), {TIE}) AS path_rank FROM c)
        SELECT qid, cand, path_rank, via, l, mid, rel1, rel2, round(score, 4), n_paths_all FROM d
        {f'WHERE path_rank <= {k}' if k else ''} ORDER BY qid, cand, path_rank""").fetchall()


def open_paths(memory="5GB", threads=2):
    """a connection with the cached widest path table p (built if missing)"""
    con = connect(memory, threads)
    build_paths(con, C.cache_path(f"paths_val_a{MAX_ARTIST}_l{MAX_LABEL}.parquet"))
    return con


def per_question(con, val, quick):
    path = C.cache_path("kg_only_grid_val_quick.json" if quick else "kg_only_grid_val.json")
    if os.path.exists(path):
        raw = json.load(open(path, encoding="utf-8"))
        return {tuple(json.loads(c)): np.array(r) for c, r in raw.items()}
    con.execute(f"""CREATE TABLE ans AS SELECT qid, positive FROM read_json('{C.ROOT}/data/answer_key/answers_val.jsonl',
                    columns={{'qid': 'VARCHAR', 'positive': 'VARCHAR', 'pos_listeners': 'INTEGER'}})""")
    con.execute("""CREATE TABLE f0 AS SELECT q.qid, q.cand, md5(q.cand || q.qid) AS t, q.cand = a.positive AS is_ans
                   FROM qc q JOIN ans a USING (qid)""")
    order = {qid: i for i, qid in enumerate(val.qids)}
    hubs = [CURRENT_HUB, (100, 500)] if quick else HUBS
    schemes = ["hand-set", "uniform"] if quick else list(SCHEMES)
    out = {}
    for da, dl in hubs:
        for scheme in schemes:
            table, default = SCHEMES[scheme]
            score = (f"CASE via WHEN 'direct' THEN 2.0 * ({w('rel1', table, default)}) * log2(1 + plays) "
                     f"ELSE ({w('rel1', table, default)}) * ({w('rel2', table, default)}) / log2(2 + size) * log2(1 + plays) END")
            con.execute(f"""CREATE OR REPLACE TEMP TABLE d AS
                WITH a AS (SELECT *, {score} AS score FROM p
                           WHERE via = 'direct' OR (via = 'artist' AND size <= {da}) OR (via = 'label' AND size <= {dl})),
                b AS (SELECT * FROM a QUALIFY row_number() OVER (PARTITION BY qid, cand, coalesce(mid, 'direct:' || l) ORDER BY score DESC, l, {TIE}) = 1),
                c AS (SELECT * FROM b QUALIFY row_number() OVER (PARTITION BY qid, cand, l ORDER BY score DESC, coalesce(mid, ''), {TIE}) = 1)
                SELECT qid, cand, round(score, 4) AS s,
                       row_number() OVER (PARTITION BY qid, cand ORDER BY score DESC, l, coalesce(mid, ''), {TIE}) AS path_rank FROM c""")
            for k in KS:
                if quick and k not in (3, None):
                    continue
                rows = con.execute(f"""
                    WITH s AS (SELECT qid, cand, sum(s) AS sc FROM d {f'WHERE path_rank <= {k}' if k else ''} GROUP BY 1, 2),
                    f AS (SELECT f0.*, coalesce(s.sc, 0) AS sc FROM f0 LEFT JOIN s USING (qid, cand)),
                    x AS (SELECT qid, sc AS a_sc, t AS a_t FROM f WHERE is_ans)
                    SELECT f.qid, 1 + count(*) FILTER (WHERE f.sc > x.a_sc OR (f.sc = x.a_sc AND f.t < x.a_t))
                    FROM f JOIN x USING (qid) GROUP BY 1""").fetchall()
                r = np.zeros(val.n)
                for qid, rk in rows:
                    r[order[qid]] = rk
                out[(da, dl, scheme, k)] = r
            h, n = C.hit_ndcg(out[(da, dl, scheme, 3 if quick else 3)])
            C.log(f"hub {da}/{dl}, {scheme}, 3 paths: HR@10 {C.m4(h):.4f} NDCG@10 {C.m4(n):.4f}")
    json.dump({json.dumps(list(c)): r.tolist() for c, r in out.items()}, open(path, "w", encoding="utf-8"))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="2 hub settings, 2 weight schemes, 2 path counts")
    ap.add_argument("--memory", default="5GB", help="DuckDB memory limit (default 5GB)")
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    val = C.Val()
    con = connect(args.memory, args.threads)
    build_paths(con, C.cache_path(f"paths_val_a{MAX_ARTIST}_l{MAX_LABEL}.parquet"))
    n_paths = con.execute("SELECT count(*), count(DISTINCT qid || cand) FROM p").fetchone()
    C.log(f"{n_paths[0]:,} paths (widest hub thresholds) for {n_paths[1]:,} question-candidate pairs")
    ranks = per_question(con, val, args.quick)
    perq = {c: C.hit_ndcg(r) for c, r in ranks.items()}
    o = C.out_dir(args.quick)

    # checks against the committed outputs
    tuned = json.load(open(f"{C.ROOT}/reports/kg_tuning_strict.json", encoding="utf-8"))
    checks = []
    for g in tuned["grid"]:
        key = (g["D_ARTIST"], g["D_LABEL"], "hand-set", 3)
        if key in perq:
            got = (C.m4(perq[key][0]), C.m4(perq[key][1]))
            checks.append((key[:2], (g["val_HR@10"], g["val_NDCG@10"]), got,
                           abs(got[0] - g["val_HR@10"]) < 1e-9 and abs(got[1] - g["val_NDCG@10"]) < 1e-9))
    bad = [c for c in checks if not c[3]]
    C.log(f"check: {len(checks) - len(bad)} of {len(checks)} hub settings give the HR@10 / NDCG@10 of kg_tuning_strict.json"
          + (f"; differ: {[(c[0], c[1], c[2]) for c in bad]}" if bad else ""))
    cur_key = (*CURRENT_HUB, *CURRENT_KG)
    C.log(f"check: current KG-only HR@10 {C.m4(perq[cur_key][0]):.4f} NDCG@10 {C.m4(perq[cur_key][1]):.4f} (committed 0.346 / 0.22)")
    check_lines = [f"Check: {len(checks) - len(bad)} of {len(checks)} hub settings give exactly the HR@10 / NDCG@10 of "
                   "reports/kg_tuning_strict.json" + (f" (differ: {[(c[0], c[1], c[2]) for c in bad]})" if bad else "") + "."]

    # item 2: hub thresholds, current KG-only
    hub_perq = {(da, dl): perq[(da, dl, *CURRENT_KG)] for (da, dl, s, k) in perq if (s, k) == CURRENT_KG}
    hub_rule = lambda h, n, m, c: (C.m4(n[m]), -c[1], -c[0])   # noqa: E731  (kg06: NDCG@10, smaller label, smaller artist)
    picks, nested, all_pick = C.nested_rule_based(val, hub_perq, hub_rule, CURRENT_HUB)
    every = np.ones(val.n, bool)
    order = sorted(hub_perq, key=lambda c: hub_rule(*hub_perq[c], every, c), reverse=True)
    extra = check_lines + ["", "Setting = artist neighbour limit, label size limit.", ""] + C.cv_table(
        val, [(C.fmt(c), *hub_perq[c], c == all_pick, c == CURRENT_HUB) for c in order],
        "NDCG@10, ties: smaller label limit, then smaller artist limit; KG-only is not trained, so this is its score on all "
        "validation questions")
    L, d2 = C.summary_lines("Hub thresholds: nested choice (15 settings, KG-only with hand-set weights and 3 paths)", val,
                            picks, nested, hub_perq[CURRENT_HUB], CURRENT_HUB, all_pick, extra)
    C.write(os.path.join(o, "hub_val.md"), L, os.path.join(o, "hub_val.json"),
            {"current": CURRENT_HUB, "picks": picks, "all_pick": all_pick, "checks": checks,
             "nested": {"HR@10": C.m4(nested[0]), "NDCG@10": C.m4(nested[1])},
             "current_same_questions": {"HR@10": C.m4(hub_perq[CURRENT_HUB][0]), "NDCG@10": C.m4(hub_perq[CURRENT_HUB][1])},
             "nested_minus_current": d2,
             "environment": C.environment()})

    # item 3: paths kept and relation weights, with each fold's hub thresholds
    cfgs = [(s, k) for s in SCHEMES for k in KS if (picks[0][0], picks[0][1], s, k) in perq]
    hit, nd, picks3 = np.zeros(val.n), np.zeros(val.n), {}
    for k in range(C.FOLDS):
        hub = picks[k]
        sub = {c: perq[(*hub, *c)] for c in cfgs if (*hub, *c) in perq}
        inner, outer = val.fold != k, val.fold == k
        p = C.select(list(sub), lambda c: C.ndcg_only(*sub[c], inner), CURRENT_KG)
        picks3[k] = (*hub, *p)
        hit[outer], nd[outer] = sub[p][0][outer], sub[p][1][outer]
    every = np.ones(val.n, bool)
    sub = {c: perq[(*all_pick, *c)] for c in cfgs if (*all_pick, *c) in perq}
    all3 = (*all_pick, *C.select(list(sub), lambda c: C.ndcg_only(*sub[c], every), CURRENT_KG))
    rows3 = [(*all_pick, *c) for c in cfgs if (*all_pick, *c) in perq]
    rows3.sort(key=lambda c: C.ndcg_only(*perq[c], every), reverse=True)
    extra = ["Setting = artist limit, label limit, relation weights, paths kept per candidate.", "",
             f"With the hub thresholds chosen on all validation ({C.fmt(all_pick)}):", ""] + C.cv_table(
        val, [(C.fmt(c), *perq[c], c == all3, c == cur_key) for c in rows3],
        "NDCG@10; KG-only is not trained, so this is its score on all validation questions")
    L, d3 = C.summary_lines("KG-only: nested choice of hub thresholds, then paths kept and relation weights", val, picks3,
                            (hit, nd), perq[cur_key], cur_key, all3, extra)
    C.write(os.path.join(o, "kg_only_val.md"), L, os.path.join(o, "kg_only_val.json"),
            {"current": cur_key, "picks": picks3, "all_pick": all3,
             "nested": {"HR@10": C.m4(hit), "NDCG@10": C.m4(nd)},
             "current_same_questions": {"HR@10": C.m4(perq[cur_key][0]), "NDCG@10": C.m4(perq[cur_key][1])},
             "nested_minus_current": d3,
             "paths": n_paths, "environment": C.environment()})


if __name__ == "__main__":
    main()
