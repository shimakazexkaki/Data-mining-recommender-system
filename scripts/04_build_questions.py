"""Step 4: build the validation and test questions (exam papers) and their answer keys.

One question per eligible user per split:
  answer (positive): a cold artist the user started listening to in that period
      val : never heard before 2025 (not as primary artist, not as featured artist), >= 5 plays as primary artist in 2025H1
      test: never heard before 2025H2 (primary or featured), >= 5 plays as primary artist in 2025H2
      if a user has several, one is picked at random (md5, seed below)
  99 wrong options (negatives): cold artists the user never heard (primary or featured) in ANY period, drawn at random from the
      same popularity bucket as the answer, so popularity alone cannot find the answer.
      bucket = exact number of 2024 listeners x quartile of 2024 plays among cold artists with that listener count.
      History of this choice (all measured with the MostPop check in 05):
        listener ranges only            -> MostPop 12.8% vs 10.2% random (answers have more plays)
        listener ranges x plays quartile -> still ~2.5 points too high on validation (answers sit at the top of a range)
        exact listeners x plays quartile -> within the +-1 point noise band  <- used
  the 100 candidates are shuffled (LLMs prefer early options; a fixed position would leak the answer)
Randomness uses md5(...|seed) so the same seed gives the same questions on any machine / DuckDB version.

Output:
  data/inputs/questions_{val,test}.jsonl      {qid, split, user_id, candidates[100], seed}   <- methods read this
  data/answer_key/answers_{val,test}.jsonl    {qid, positive, pos_listeners}                 <- only the evaluator reads this
usage: python 04_build_questions.py <root>
"""
import json, sys
import duckdb

ROOT = sys.argv[1]
SEED = "2026"
INP, KEY = f"{ROOT}/data/inputs", f"{ROOT}/data/answer_key"
con = duckdb.connect()
con.execute("SET enable_progress_bar=false; SET memory_limit='5GB'; SET threads=2; SET preserve_insertion_order=false")
con.execute(f"CREATE TABLE periods AS SELECT * FROM read_parquet('{KEY}/user_artist_periods/*.parquet')")
con.execute(f"CREATE TABLE users AS SELECT user_id FROM read_parquet('{INP}/users.parquet') WHERE eligible")
LB = "CASE WHEN l = 3 THEN '3' WHEN l = 4 THEN '4' WHEN l <= 6 THEN '5-6' WHEN l <= 9 THEN '7-9' WHEN l <= 14 THEN '10-14' ELSE '15+' END"
# bucket = exact listener count x quartile of 2024 plays within that count (both are popularity; matching only one leaks the other)
con.execute(f"""CREATE TABLE cold AS
    SELECT artist, l, l::VARCHAR || '|q' || ntile(4) OVER (PARTITION BY l ORDER BY plays, artist) AS bucket
    FROM (SELECT artist, listeners_2024 AS l, plays_2024 AS plays, {LB} AS lb
          FROM read_parquet('{INP}/artist_popularity_2024.parquet') WHERE popularity_class = 'cold')""")

COND = {"val": "p.plays_lookback = 0 AND p.plays_2024 = 0 AND p.feat_lookback = 0 AND p.feat_2024 = 0 AND p.plays_2025h1 >= 5",
        "test": "p.plays_lookback = 0 AND p.plays_2024 = 0 AND p.plays_2025h1 = 0 AND p.feat_lookback = 0 AND p.feat_2024 = 0 AND p.feat_2025h1 = 0 AND p.plays_2025h2 >= 5"}
stats = {}
for split, cond in COND.items():
    # all possible answers, then one per user
    con.execute(f"""CREATE OR REPLACE TABLE pos_all AS
        SELECT p.user_id, p.artist, c.l, c.bucket FROM periods p JOIN users USING (user_id) JOIN cold c USING (artist) WHERE {cond}""")
    con.execute(f"""CREATE OR REPLACE TABLE picked AS
        SELECT * FROM pos_all QUALIFY row_number() OVER (PARTITION BY user_id ORDER BY md5(artist || '|' || user_id || '|pick|{SEED}')) = 1""")
    con.execute(f"""CREATE OR REPLACE TABLE q AS
        SELECT '{split}-' || lpad(CAST(row_number() OVER (ORDER BY user_id) AS VARCHAR), 5, '0') AS qid,
               user_id, artist AS positive, l AS pos_listeners, bucket FROM picked""")
    # 99 negatives from the same bucket, never played by this user in any period
    con.execute(f"""CREATE OR REPLACE TABLE neg AS
        SELECT q.qid, c.artist FROM q JOIN cold c ON c.bucket = q.bucket AND c.artist <> q.positive
        WHERE NOT EXISTS (SELECT 1 FROM periods h WHERE h.user_id = q.user_id AND h.artist = c.artist)
        QUALIFY row_number() OVER (PARTITION BY q.qid ORDER BY md5(c.artist || '|' || q.qid || '|neg|{SEED}')) <= 99""")
    # shuffle the 100 candidates
    con.execute(f"""CREATE OR REPLACE TABLE cand AS
        SELECT qid, list(artist ORDER BY md5(artist || '|' || qid || '|shuffle|{SEED}')) AS candidates
        FROM (SELECT qid, positive AS artist FROM q UNION ALL SELECT qid, artist FROM neg) GROUP BY qid""")
    con.execute(f"""COPY (SELECT q.qid, '{split}' AS split, q.user_id, c.candidates, {SEED} AS seed
                          FROM q JOIN cand c USING (qid) ORDER BY q.qid) TO '{INP}/questions_{split}.jsonl' (FORMAT JSON)""")
    con.execute(f"COPY (SELECT qid, positive, pos_listeners FROM q ORDER BY qid) TO '{KEY}/answers_{split}.jsonl' (FORMAT JSON)")
    stats[split] = dict(
        users_with_any_answer=con.execute("SELECT count(DISTINCT user_id) FROM pos_all").fetchone()[0],
        answer_pairs=con.execute("SELECT count(*) FROM pos_all").fetchone()[0],
        questions=con.execute("SELECT count(*) FROM q").fetchone()[0],
        min_candidates=con.execute("SELECT min(len(candidates)) FROM cand").fetchone()[0],
        by_bucket=dict(con.execute("SELECT bucket, count(*) FROM q GROUP BY 1 ORDER BY min(pos_listeners)").fetchall()))
    print(split, json.dumps(stats[split]), flush=True)
json.dump(stats, open(f"{ROOT}/reports/question_stats.json", "w"), indent=1)
# record the question rules in the manifest
man_path = f"{ROOT}/config/manifest.json"
man = json.load(open(man_path, encoding="utf-8"))
man["questions"] = {
    "per_user_per_split": 1, "candidates": 100, "wrong_options": 99,
    "answer_val": "cold; never heard before 2025 (neither as primary nor as featured artist); >= 5 plays as primary artist in 2025H1",
    "answer_test": "cold; never heard before 2025H2 (neither as primary nor as featured artist); >= 5 plays as primary artist in 2025H2",
    "wrong_option_rule": "cold; never heard by the user (primary or featured) in any period; same bucket as the answer",
    "bucket": "exact listeners_2024 x quartile of plays_2024 among cold artists with the same listener count",
    "randomness": "md5(... | seed); pick / neg / shuffle use different salts",
    "seed": int(SEED),
    "counts": {k: v["questions"] for k, v in stats.items()}}
json.dump(man, open(man_path, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
