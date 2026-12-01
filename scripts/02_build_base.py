"""Step 2: turn the per-file aggregates from step 1 into DuckDB base tables.

Input : <agg_dir>/*.agg.parquet and *.credits.parquet   (from 01_extract_listens.py)
Output: <db> with tables
  cmap    artist_credit_id -> primary artist MBID (first artist of the credit), all MBIDs, number of artists
  adict   integer artist id (aid) <-> MBID   (integer keys keep the big aggregations small)
  ucand   users with >= 30 distinct credits in 2024 and >= 1 listen in 2025H2 (superset of the sampling frame)
  ustat   per candidate user: distinct primary artists in 2024 (dH), plays per period
  uap      user x artist x period plays, only for users any experiment may sample (artist = primary artist)
  uap_feat user x artist x period plays where the artist is credited but NOT first ("feat." etc.), same users;
           used so that an artist the user already heard as a featured artist does not count as "new"
Periods: 0 = lookback (2023-02-16..2023-12-31), 1 = 2024, 2 = 2025H1, 3 = 2025H2.
usage: python 02_build_base.py <agg_dir> <db>
"""
import sys
import duckdb

AGG_DIR, DB = sys.argv[1], sys.argv[2]
AGG, CRED = f"{AGG_DIR}/*.agg.parquet", f"{AGG_DIR}/*.credits.parquet"
con = duckdb.connect(DB)
con.execute("SET enable_progress_bar=false; SET memory_limit='5GB'; SET threads=2; SET preserve_insertion_order=false")

con.execute(f"""
CREATE OR REPLACE TABLE cmap AS
SELECT artist_credit_id, min(mbids_min) AS mbids, split_part(min(mbids_min), ',', 1) AS artist_mbid,
       len(string_split(min(mbids_min), ',')) AS n_artists
FROM read_parquet('{CRED}') WHERE mbids_min IS NOT NULL AND mbids_min <> '' GROUP BY 1""")
con.execute("CREATE OR REPLACE TABLE adict AS SELECT row_number() OVER (ORDER BY artist_mbid) AS aid, artist_mbid AS mbid FROM (SELECT DISTINCT artist_mbid FROM cmap)")
con.execute("CREATE OR REPLACE TABLE cmap_i AS SELECT c.artist_credit_id, d.aid FROM cmap c JOIN adict d ON d.mbid = c.artist_mbid")
# users that can possibly be in the frame (distinct credits >= distinct primary artists, so this is a safe superset)
con.execute(f"""
CREATE OR REPLACE TABLE ucand AS
SELECT user_id FROM read_parquet('{AGG}') GROUP BY 1
HAVING count(DISTINCT artist_credit_id) FILTER (WHERE period = 1) >= 30
   AND coalesce(sum(n) FILTER (WHERE period = 3), 0) > 0""")
con.execute(f"""
CREATE OR REPLACE TABLE ustat AS
SELECT a.user_id,
  count(DISTINCT m.aid) FILTER (WHERE a.period = 1) AS dH,
  coalesce(sum(a.n) FILTER (WHERE a.period = 1), 0) AS nH,
  coalesce(sum(a.n) FILTER (WHERE a.period = 2), 0) AS nV,
  coalesce(sum(a.n) FILTER (WHERE a.period = 3), 0) AS nT
FROM read_parquet('{AGG}') a JOIN ucand USING (user_id) JOIN cmap_i m USING (artist_credit_id)
GROUP BY 1""")
con.execute("""
CREATE OR REPLACE TABLE samp_users AS
SELECT user_id FROM (SELECT user_id FROM ustat WHERE dH >= 30 AND nT > 0 ORDER BY hash(user_id + 42) LIMIT 10000)
UNION
SELECT user_id FROM (SELECT user_id FROM ustat WHERE dH >= 30 AND nT > 0 ORDER BY hash(user_id + 7) LIMIT 5000)""")
con.execute(f"""
CREATE OR REPLACE TABLE uap AS
SELECT a.user_id, m.aid AS artist, a.period, sum(a.n)::BIGINT AS n
FROM read_parquet('{AGG}') a JOIN samp_users USING (user_id) JOIN cmap_i m USING (artist_credit_id)
GROUP BY 1, 2, 3""")
con.execute(f"""
CREATE OR REPLACE TABLE uap_feat AS
SELECT a.user_id, c.mbid AS artist, a.period, sum(a.n)::BIGINT AS n
FROM read_parquet('{AGG}') a JOIN samp_users USING (user_id)
JOIN (SELECT artist_credit_id, unnest(list_slice(string_split(mbids, ','), 2, 1000)) AS mbid FROM cmap WHERE n_artists >= 2) c
  USING (artist_credit_id)
GROUP BY 1, 2, 3""")
print("done:", con.execute("SELECT count(*) FROM ustat WHERE dH >= 30 AND nT > 0").fetchone()[0], "users in the sampling frame")
