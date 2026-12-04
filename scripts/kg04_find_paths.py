"""kg04: for every question, find up to 3 KG paths (at most 2 hops) from the user's liked artists to each candidate.

Reads only method-side files (data/inputs): questions, user_history_2024, the KG. Never reads answer_key.
  liked artists = >= 5 plays in 2024 (all of them, not only the top-20 shown in the prompt)
  path types:
    direct : candidate --rel--> liked artist                              (1 hop)
    artist : candidate --rel--> X --rel--> liked artist                    (2 hops, X = an artist)
    label  : candidate --released on--> label <--released on-- liked artist (2 hops, via a label)
  hubs are not allowed in the middle: artists with more than D_ARTIST neighbours, labels with more than D_LABEL artists
  score = hop bonus x relation weights x specificity of the middle node x how much the user likes the start artist
      relation weights (first guess, to be tuned on validation): member_of 1.0, collaboration 0.9, co_credited 0.8,
      label 0.6, other 0.3; specificity = 1 / log2(2 + size of the middle node); liking = log2(1 + plays_2024)
  diversity: at most one path per middle node and one per liked artist, then the best K (=3) per candidate
  time filter (see kg03): each split uses the cut at its own start, so its paths contain no relation added to
      MusicBrainz after its answers started to be heard:
        strict          validation -> ok_strict_val (cut 2025-01-01), test -> ok_strict (cut 2025-07-01)   [main KG]
        date            validation -> ok_date_val,                    test -> ok_date
        strict_testcut  both splits -> ok_strict (the first build, where validation also used the test cut; for comparison)
        date_testcut    both splits -> ok_date
      the hub sizes (artist neighbours, label sizes) are counted on the same filtered graph, per split
Output: data/inputs/kg_paths_<split>.parquet
  qid, candidate, path_rank, via, start_artist, mid, rel1, rel2, score, n_paths_all, path_text
usage: python kg04_find_paths.py <root> <mode: strict|date|strict_testcut|date_testcut> [D_ARTIST=100] [D_LABEL=500] [exclude_rels=comma list, for ablation] [out_suffix] [splits=val,test]
"""
import json, os, sys, tempfile
import duckdb

ROOT, MODE = sys.argv[1].replace("\\", "/"), sys.argv[2]
D_ARTIST = int(sys.argv[3]) if len(sys.argv) > 3 else 100
D_LABEL = int(sys.argv[4]) if len(sys.argv) > 4 else 500
EXCLUDE = [r for r in (sys.argv[5] if len(sys.argv) > 5 else "").split(",") if r]
SUFFIX = sys.argv[6] if len(sys.argv) > 6 else ""
SPLITS = (sys.argv[7] if len(sys.argv) > 7 else "val,test").split(",")
K, BATCH = 3, 800
INP, KG = f"{ROOT}/data/inputs", f"{ROOT}/data/inputs/kg"
OK_COL = {"strict": {"val": "ok_strict_val", "test": "ok_strict"}, "date": {"val": "ok_date_val", "test": "ok_date"},
          "strict_testcut": {"val": "ok_strict", "test": "ok_strict"}, "date_testcut": {"val": "ok_date", "test": "ok_date"}}[MODE]
W = "CASE {r} WHEN 'member_of' THEN 1.0 WHEN 'collaboration' THEN 0.9 WHEN 'co_credited' THEN 0.8 " \
    "WHEN 'released_on' THEN 0.6 WHEN 'label_relation' THEN 0.6 ELSE 0.3 END"
excl = "(" + ",".join(f"'{r}'" for r in EXCLUDE) + ")" if EXCLUDE else "('')"

con = duckdb.connect()
con.execute("SET enable_progress_bar=false; SET memory_limit='5GB'; SET threads=2; SET preserve_insertion_order=false; "
            f"SET temp_directory='{os.path.join(tempfile.gettempdir(), 'duckdb_kg4')}'".replace("\\", "/"))
con.execute(f"CREATE TABLE nodes AS SELECT * FROM read_parquet('{KG}/nodes/*.parquet')")
con.execute(f"""CREATE TABLE pnames AS SELECT artist AS id, name FROM read_parquet('{INP}/artist_popularity_2024.parquet')""")
con.execute(f"CREATE TABLE hist AS SELECT * FROM read_parquet('{INP}/user_history_2024/*.parquet')")

for split in SPLITS:
    OK = OK_COL[split]  # the time filter of this split
    con.execute(f"CREATE OR REPLACE TABLE ea AS SELECT src, dst, rel, phrase FROM read_parquet('{KG}/edges_artist/*.parquet') WHERE {OK} AND rel NOT IN {excl}")
    con.execute("CREATE OR REPLACE TABLE deg AS SELECT src AS artist, count(DISTINCT dst) AS deg FROM ea GROUP BY 1")
    con.execute(f"""CREATE OR REPLACE TABLE el AS SELECT artist, label, phrase, rel
                   FROM read_parquet('{KG}/edges_label/*.parquet') WHERE {OK} AND rel NOT IN {excl}""")
    con.execute("CREATE OR REPLACE TABLE lsize AS SELECT label, count(DISTINCT artist) AS size FROM el GROUP BY 1")
    con.execute(f"""CREATE OR REPLACE TABLE qc AS
        SELECT qid, user_id, unnest(candidates) AS cand FROM read_json('{INP}/questions_{split}.jsonl',
          columns={{'qid': 'VARCHAR', 'split': 'VARCHAR', 'user_id': 'BIGINT', 'candidates': 'VARCHAR[]', 'seed': 'INTEGER'}})""")
    con.execute("""CREATE OR REPLACE TABLE liked AS
        SELECT h.user_id, h.artist AS l, h.plays_2024 AS plays FROM hist h WHERE h.plays_2024 >= 5
        AND h.user_id IN (SELECT DISTINCT user_id FROM qc)""")
    qids = [r[0] for r in con.execute("SELECT DISTINCT qid FROM qc ORDER BY qid").fetchall()]
    con.execute("""CREATE OR REPLACE TABLE paths_all (qid VARCHAR, cand VARCHAR, l VARCHAR, mid VARCHAR, via VARCHAR,
                   rel1 VARCHAR, ph1 VARCHAR, rel2 VARCHAR, ph2 VARCHAR, score DOUBLE)""")
    for b in range(0, len(qids), BATCH):
        lo, hi = qids[b], qids[min(b + BATCH, len(qids)) - 1]
        con.execute(f"CREATE OR REPLACE TEMP TABLE q AS SELECT * FROM qc WHERE qid BETWEEN '{lo}' AND '{hi}'")
        # 1 hop
        con.execute(f"""INSERT INTO paths_all
            SELECT q.qid, q.cand, e.dst, NULL, 'direct', e.rel, e.phrase, NULL, NULL,
                   2.0 * ({W.format(r='e.rel')}) * log2(1 + lk.plays)
            FROM q JOIN ea e ON e.src = q.cand JOIN liked lk ON lk.user_id = q.user_id AND lk.l = e.dst""")
        # 2 hops through an artist X (not a hub, not itself a liked artist -> that case is a 1-hop path from X)
        con.execute(f"""INSERT INTO paths_all
            SELECT q.qid, q.cand, e2.dst, e1.dst, 'artist', e1.rel, e1.phrase, e2.rel, e2.phrase,
                   ({W.format(r='e1.rel')}) * ({W.format(r='e2.rel')}) / log2(2 + d.deg) * log2(1 + lk.plays)
            FROM q JOIN ea e1 ON e1.src = q.cand JOIN deg d ON d.artist = e1.dst AND d.deg <= {D_ARTIST}
            JOIN ea e2 ON e2.src = e1.dst AND e2.dst <> q.cand
            JOIN liked lk ON lk.user_id = q.user_id AND lk.l = e2.dst
            WHERE NOT EXISTS (SELECT 1 FROM liked x WHERE x.user_id = q.user_id AND x.l = e1.dst)""")
        # 2 hops through a label (not a hub label)
        con.execute(f"""INSERT INTO paths_all
            SELECT q.qid, q.cand, e2.artist, e1.label, 'label', e1.rel, e1.phrase, e2.rel, e2.phrase,
                   ({W.format(r='e1.rel')}) * ({W.format(r='e2.rel')}) / log2(2 + s.size) * log2(1 + lk.plays)
            FROM q JOIN el e1 ON e1.artist = q.cand JOIN lsize s ON s.label = e1.label AND s.size <= {D_LABEL}
            JOIN el e2 ON e2.label = e1.label AND e2.artist <> q.cand
            JOIN liked lk ON lk.user_id = q.user_id AND lk.l = e2.artist""")
    # diversity + top K. TIE: when two edges between the same nodes have the same weight (e.g. "released on" and
    # "signed by" to the same label), pick by relation and phrase, so the same input always gives the same path text.
    # (The first build had no such tie-break: about 1% of the kept paths can show the other, equally weighted phrase.)
    TIE = "rel1, coalesce(rel2, ''), ph1, coalesce(ph2, '')"
    con.execute(f"""CREATE OR REPLACE TABLE top AS
        WITH a AS (SELECT *, count(*) OVER (PARTITION BY qid, cand) AS n_paths_all FROM paths_all),
        b AS (SELECT * FROM a QUALIFY row_number() OVER (PARTITION BY qid, cand, coalesce(mid, 'direct:' || l) ORDER BY score DESC, l, {TIE}) = 1),
        c AS (SELECT * FROM b QUALIFY row_number() OVER (PARTITION BY qid, cand, l ORDER BY score DESC, coalesce(mid, ''), {TIE}) = 1)
        SELECT *, row_number() OVER (PARTITION BY qid, cand ORDER BY score DESC, l, coalesce(mid, ''), {TIE}) AS path_rank
        FROM c QUALIFY path_rank <= {K}""")
    out = f"{INP}/kg_paths_{split}{SUFFIX}.parquet"
    con.execute(f"""COPY (
        SELECT t.qid, t.cand AS candidate, t.path_rank, t.via, t.l AS start_artist, t.mid, t.rel1, t.rel2,
               round(t.score, 4) AS score, t.n_paths_all,
               CASE t.via
                 WHEN 'direct' THEN coalesce(c.name, t.cand) || ' --[' || t.ph1 || ']--> ' || coalesce(s.name, t.l)
                 WHEN 'artist' THEN coalesce(c.name, t.cand) || ' --[' || t.ph1 || ']--> ' || coalesce(m.name, t.mid)
                                    || ' --[' || t.ph2 || ']--> ' || coalesce(s.name, t.l)
                 ELSE coalesce(c.name, t.cand) || ' --[' || t.ph1 || ']--> label "' || coalesce(m.name, t.mid)
                      || '" <--[' || t.ph2 || ']-- ' || coalesce(s.name, t.l) END AS path_text
        FROM top t LEFT JOIN pnames c ON c.id = t.cand LEFT JOIN pnames s ON s.id = t.l LEFT JOIN nodes m ON m.id = t.mid
        ORDER BY t.qid, t.cand, t.path_rank) TO '{out}' (FORMAT PARQUET, COMPRESSION ZSTD)""")
    n_pairs = con.execute("SELECT count(*) FROM qc").fetchone()[0]
    n_with = con.execute("SELECT count(*) FROM (SELECT DISTINCT qid, cand FROM paths_all)").fetchone()[0]
    print(f"{split} [{OK}]: {n_with:,} of {n_pairs:,} (question, candidate) pairs have >= 1 path ({n_with/n_pairs:.1%}); "
          f"{con.execute('SELECT count(*) FROM top').fetchone()[0]:,} paths kept -> {out}", flush=True)

# record the settings of the main KG run in the manifest (the run without a suffix is the one methods use)
if SUFFIX == "" and not EXCLUDE:
    man_path = f"{ROOT}/config/manifest.json"
    man = json.load(open(man_path, encoding="utf-8"))
    man["kg"] = {
        "sources": {"musicbrainz_postgres_dump": "fullexport 20261128-002205, mbdump.tar.bz2, sha256 5451e4cafee47272e75801f386a8ffd36c7b08e8ee96ab357cf3689862aedc29",
                    "musicbrainz_json_artist_dump": "json-dumps 20261128-001001 (names, area, genres)",
                    "co_credits": "ListenBrainz listens in lookback + 2024, all users"},
        "relations": {"member_of": "member of band, subgroup, is person, founder, artist rename, conductor position, artistic director",
                      "collaboration": "collaboration, (vocal / instrumental) supporting musician, tribute",
                      "co_credited": "credited together on a track somebody listened to before 2025",
                      "released_on": "the artist appears on a release of that label dated before 2025-07-01",
                      "label_relation": "MusicBrainz artist-label relationship (recording contract, personal label, ...)",
                      "other": "teacher, family and other artist-artist relationships"},
        "time_filter_main": MODE,
        "time_filter_columns": OK_COL,
        "time_filter_note": "strict = relation/release dated before the cut AND its MusicBrainz row last edited before the cut; "
                            "date = only the dates. Each split uses the cut at its own start: validation 2025-01-01 (ok_*_val), "
                            "test 2025-07-01 (ok_*). Before 2026-12-04 validation also used the test cut (mode strict_testcut). "
                            "Paths with the date filter are kept as kg_paths_*_date.parquet for sensitivity analysis.",
        "excluded": "special artists (Various Artists, [unknown], ...) and special labels ([no label], ...)",
        "path_search": {"start": "all liked artists (>= 5 plays in 2024)", "max_hops": 2, "paths_per_candidate": K,
                        "hub_max_artist_neighbours": D_ARTIST, "hub_max_label_artists": D_LABEL,
                        "hub_thresholds_chosen_by": "scripts/kg06_tune_on_validation.py (validation NDCG@10 of a KG-only ranker)",
                        "relation_weights": {"member_of": 1.0, "collaboration": 0.9, "co_credited": 0.8, "label": 0.6, "other": 0.3},
                        "score": "hop bonus (direct x2) x relation weights x 1/log2(2 + middle node size) x log2(1 + plays of the start artist)"}}
    json.dump(man, open(man_path, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print("manifest updated", flush=True)
