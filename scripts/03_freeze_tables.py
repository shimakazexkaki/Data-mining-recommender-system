"""Step 3: freeze the user sample, the 2024 popularity table and per-user history, and write config/manifest.json.

Why freeze: every later step (questions, KG, methods, evaluation) must use exactly the same users and the
same definition of "cold". The sample is stored as a list, so it does not depend on DuckDB's hash() version.

Input : <db> from 02_build_base.py, and artists.parquet from kg01_mb_artist_dump.py (only for artist names)
Output (under <root>):
  data/inputs/users.parquet                  5,000 sampled users; eligible = has >= 3 cold artists in 2024
  data/inputs/user_history_2024/part-*.parquet   user_id, artist, plays_2024  <- the ONLY listening data methods may read
  data/inputs/artist_popularity_2024.parquet artist, name, listeners_2024, plays_2024, popularity_class (hot / cold / too_rare)
  data/answer_key/user_artist_periods/part-*.parquet  plays per period incl. 2025 -> only for building/checking questions
      plays_* = the artist is the primary artist of the listen; feat_* = the artist is credited but not first
  (the two big tables are split by user_id % n into parts under 25 MB; read the whole folder, e.g. read_parquet('dir/*.parquet'))
  config/manifest.json                       all definitions + frozen numbers
usage: python 03_freeze_tables.py <db> <root> <mb_artists.parquet>
"""
import glob, json, os, sys
import duckdb

DB, ROOT, MB_ART = sys.argv[1], sys.argv[2], sys.argv[3]
INP, KEY, CFG = f"{ROOT}/data/inputs", f"{ROOT}/data/answer_key", f"{ROOT}/config"
for d in (INP, KEY, CFG):
    os.makedirs(d, exist_ok=True)
N_USERS, HOT_SHARE, MIN_LISTENERS, SAMPLE_SEED = 5000, 0.10, 3, 42

con = duckdb.connect(DB, read_only=True)
con.execute("SET enable_progress_bar=false; SET memory_limit='5GB'; SET threads=2")
one = lambda sql: con.execute(sql).fetchone()[0]

# 1) user sample: frame = >= 30 distinct artists in 2024 and >= 1 listen in 2025H2
frame = one("SELECT count(*) FROM ustat WHERE dH >= 30 AND nT > 0")
con.execute(f"""CREATE TEMP TABLE users AS SELECT user_id, dH AS n_artists_2024 FROM ustat
                WHERE dH >= 30 AND nT > 0 ORDER BY hash(user_id + {SAMPLE_SEED}) LIMIT {N_USERS}""")

# 2) plays per user x artist x period (MBIDs)
# plays_* = listens where the artist is the primary (first) artist; feat_* = listens where the artist is credited
# but not first. An artist counts as "heard" if either is > 0.
con.execute("""CREATE TEMP TABLE periods AS
WITH p AS (
  SELECT u.user_id, d.mbid AS artist,
    sum(n) FILTER (WHERE period = 0) AS plays_lookback, sum(n) FILTER (WHERE period = 1) AS plays_2024,
    sum(n) FILTER (WHERE period = 2) AS plays_2025h1, sum(n) FILTER (WHERE period = 3) AS plays_2025h2
  FROM uap u JOIN users USING (user_id) JOIN adict d ON d.aid = u.artist GROUP BY 1, 2),
f AS (
  SELECT user_id, artist,
    sum(n) FILTER (WHERE period = 0) AS feat_lookback, sum(n) FILTER (WHERE period = 1) AS feat_2024,
    sum(n) FILTER (WHERE period = 2) AS feat_2025h1, sum(n) FILTER (WHERE period = 3) AS feat_2025h2
  FROM uap_feat JOIN users USING (user_id) GROUP BY 1, 2)
SELECT coalesce(p.user_id, f.user_id) AS user_id, coalesce(p.artist, f.artist) AS artist,
  coalesce(p.plays_lookback, 0)::INT AS plays_lookback, coalesce(p.plays_2024, 0)::INT AS plays_2024,
  coalesce(p.plays_2025h1, 0)::INT AS plays_2025h1, coalesce(p.plays_2025h2, 0)::INT AS plays_2025h2,
  coalesce(f.feat_lookback, 0)::INT AS feat_lookback, coalesce(f.feat_2024, 0)::INT AS feat_2024,
  coalesce(f.feat_2025h1, 0)::INT AS feat_2025h1, coalesce(f.feat_2025h2, 0)::INT AS feat_2025h2
FROM p FULL OUTER JOIN f ON p.user_id = f.user_id AND p.artist = f.artist""")

# 3) popularity = distinct listeners in 2024 among the sampled users
con.execute("""CREATE TEMP TABLE pop AS SELECT artist, count(*)::INT AS listeners_2024, sum(plays_2024)::BIGINT AS plays_2024
               FROM periods WHERE plays_2024 > 0 GROUP BY 1""")
n_art = one("SELECT count(*) FROM pop")
# hot = listeners >= L, with L the smallest count such that at most 10% of artists are hot (ties are never split)
L = one(f"""SELECT min(l) FROM (SELECT DISTINCT listeners_2024 AS l FROM pop) t
            WHERE (SELECT count(*) FROM pop WHERE listeners_2024 >= t.l) <= {HOT_SHARE} * {n_art}""")
con.execute(f"""CREATE TEMP TABLE pop2 AS
SELECT p.artist, m.name, p.listeners_2024, p.plays_2024,
       CASE WHEN p.listeners_2024 >= {L} THEN 'hot' WHEN p.listeners_2024 >= {MIN_LISTENERS} THEN 'cold' ELSE 'too_rare' END AS popularity_class
FROM pop p LEFT JOIN read_parquet('{MB_ART}') m ON m.id = p.artist""")
con.execute("""CREATE TEMP TABLE users2 AS
SELECT u.user_id, u.n_artists_2024, coalesce(c.n_cold, 0)::INT AS n_cold_artists_2024, coalesce(c.n_cold, 0) >= 3 AS eligible
FROM users u LEFT JOIN (SELECT p.user_id, count(*) AS n_cold FROM periods p JOIN pop2 USING (artist)
                        WHERE p.plays_2024 > 0 AND popularity_class = 'cold' GROUP BY 1) c USING (user_id)""")

# 4) export
opt = "(FORMAT PARQUET, COMPRESSION ZSTD)"
con.execute(f"COPY (SELECT * FROM users2 ORDER BY user_id) TO '{INP}/users.parquet' {opt}")
def copy_parts(select, where, order, out_dir, n):
    os.makedirs(out_dir, exist_ok=True)
    for f in glob.glob(f"{out_dir}/*.parquet"):
        os.remove(f)
    for i in range(n):
        con.execute(f"COPY ({select} WHERE {where} user_id % {n} = {i} ORDER BY {order}) TO '{out_dir}/part-{i}.parquet' {opt}")


copy_parts("SELECT user_id, artist, plays_2024 FROM periods", "plays_2024 > 0 AND", "user_id, plays_2024 DESC, artist",
           f"{INP}/user_history_2024", 4)
con.execute(f"COPY (SELECT * FROM pop2 ORDER BY listeners_2024 DESC, plays_2024 DESC, artist) TO '{INP}/artist_popularity_2024.parquet' {opt}")
copy_parts("SELECT * FROM periods", "", "user_id, artist", f"{KEY}/user_artist_periods", 10)

counts = dict(con.execute("SELECT popularity_class, count(*) FROM pop2 GROUP BY 1").fetchall())
manifest = {
    "data_versions": {
        "listenbrainz_spark_dump": "listenbrainz-dump-2789-20261115-000003-full (data.metabrainz.org, fullexport)",
        "musicbrainz_json_dump": "20261128-001001 (data.metabrainz.org, json-dumps)"},
    "time_split_utc_by_listened_at": {
        "lookback": ["2023-02-16", "2023-12-31", "only used to check that a positive is really new"],
        "history": ["2024-01-01", "2024-12-31", "the only period methods may see"],
        "validation": ["2025-01-01", "2025-06-30", "answers of validation questions"],
        "test": ["2025-07-01", "2025-12-31", "answers of test questions"]},
    "artist_of_a_listen": "primary artist = first MBID of the listen's artist credit",
    "user_sample": {"frame": ">= 30 distinct artists in history and >= 1 listen in the test period",
                    "frame_size": frame, "n": N_USERS,
                    "frozen_list": "data/inputs/users.parquet (drawn with DuckDB hash(user_id + 42); the list, not the hash, is the source of truth)"},
    "popularity": "distinct listeners in history (2024) among the sampled users",
    "hot": f"listeners_2024 >= {L} (smallest threshold with <= 10% of artists hot; ties are never split)",
    "cold": f"{MIN_LISTENERS} <= listeners_2024 <= {L - 1}",
    "too_rare": f"listeners_2024 < {MIN_LISTENERS} (not used as candidates)",
    "eligible_user": ">= 3 cold artists in history (and the frame conditions)",
    "liked_artists": ">= 5 plays in history; the top-20 by plays go into the prompt; KG path search starts from all of them",
    "frozen_numbers": {"artists_in_history": n_art, "hot_threshold_listeners": L, "n_hot": counts.get("hot", 0),
                       "n_cold": counts.get("cold", 0), "n_too_rare": counts.get("too_rare", 0),
                       "eligible_users": one("SELECT count(*) FROM users2 WHERE eligible")},
}
json.dump(manifest, open(f"{CFG}/manifest.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print(json.dumps(manifest["frozen_numbers"], indent=1), "\nframe:", frame)
