"""kg09: time-filtered artist attributes -> data/inputs/kg/artist_attributes_strict.parquet

The old data/inputs/kg/artist_attributes.parquet takes type, area, birth / formation year and genres from the artist JSON
dump, which has no time stamps (README section 7, known issue 5). This file has the same four attributes once per split,
kept only if they were last edited before the split starts, the same strict rule as the KG edges:
  validation  cut 2025-01-01      test  cut 2025-07-01
  type, area, begin_year  kept if artist.last_updated < cut. MusicBrainz keeps one time stamp per artist row, so an edit
                          to any field of the artist after the cut (name, dates, area, ...) removes all three.
  genres                  each genre on the artist is kept if its artist_tag row was last updated before the cut and
                          its vote count is above 0. Top 5 by votes (ties by name), joined with '|' like the old file;
                          n_genres_* counts all of them.
Rows: the same artists as artist_attributes.parquet (every artist in artist_popularity_2024). The old file is not
changed, so the methods whose test has already run still reproduce.
Sources: work/mbparq from kg02 (artist.parquet, core dump 20261128) and kg08 (area, artist_type, genre from the core dump;
tag, artist_tag from the derived dump 20261205, see kg08 for why the dates differ).

Before writing, the script checks that it reads the dump correctly: without any time filter, its type, area and year
must agree with the old file (same 20261128 snapshot), and its genres should mostly contain the old ones.
usage: python kg09_strict_attributes.py <mb_parquet_dir> <root>
  e.g. python scripts/kg09_strict_attributes.py work/mbparq .
outputs: data/inputs/kg/artist_attributes_strict.parquet, reports/strict_attributes_build.json
columns: artist, in_mb, and for s in (val, test): row_ok_s, type_s, area_s, begin_year_s, n_genres_s, genres_s
"""
import json, os, sys
import duckdb

MB, ROOT = [a.replace("\\", "/") for a in sys.argv[1:3]]
KG = f"{ROOT}/data/inputs/kg"
OUT = f"{KG}/artist_attributes_strict.parquet"
CUTS = {"val": "2025-01-01 00:00:00+00", "test": "2025-07-01 00:00:00+00"}
for t in ("artist", "artist_type", "area", "genre", "tag", "artist_tag"):
    if not os.path.exists(f"{MB}/{t}.parquet"):
        sys.exit(f"missing {MB}/{t}.parquet (artist comes from kg02, the others from kg08)")

con = duckdb.connect()
con.execute("SET enable_progress_bar=false; SET memory_limit='5GB'; SET threads=2; SET TimeZone='UTC'")
one = lambda sql: con.execute(sql).fetchone()
for t in ("artist", "artist_type", "area", "genre", "tag", "artist_tag"):
    con.execute(f"CREATE VIEW mb_{t} AS SELECT * FROM read_parquet('{MB}/{t}.parquet')")
con.execute(f"CREATE TABLE old AS SELECT artist, type, area, begin_year, genres FROM read_parquet('{KG}/artist_attributes.parquet')")

# one row per artist of the old file; values as in the dump, before any time filter
con.execute("""CREATE TABLE a AS
SELECT o.artist, m.id, m.id IS NOT NULL AS in_mb, t.name AS type, ar.name AS area, m.begin_year::BIGINT AS begin_year,
       m.last_updated
FROM old o LEFT JOIN mb_artist m ON m.gid = o.artist
LEFT JOIN mb_artist_type t ON t.id = m.type LEFT JOIN mb_area ar ON ar.id = m.area""")
assert one("SELECT count(*) FROM a")[0] == one("SELECT count(*) FROM old")[0], "an MBID matched two artist rows"
con.execute("""CREATE TABLE g AS
SELECT a.artist, t.name AS genre, x.count, x.last_updated
FROM a JOIN mb_artist_tag x ON x.artist = a.id JOIN mb_tag t ON t.id = x.tag
WHERE x.count > 0 AND t.name IN (SELECT name FROM mb_genre)""")


def genres(where):
    """artist -> n_genres, top-5 genres joined with '|'"""
    return f"""SELECT artist, count(*) AS n_genres,
                      string_agg(genre, '|' ORDER BY count DESC, genre) FILTER (WHERE r <= 5) AS genres
               FROM (SELECT *, row_number() OVER (PARTITION BY artist ORDER BY count DESC, genre) AS r FROM g WHERE {where})
               GROUP BY 1"""


# 1. does the script read the dump correctly? no time filter, compared with the old (JSON dump) values
con.execute(f"CREATE TABLE g_all AS {genres('true')}")
agree = {}
for c in ("type", "area", "begin_year"):
    agree[c] = one(f"SELECT avg((a.{c} IS NOT DISTINCT FROM o.{c})::INT) FROM a JOIN old o USING (artist) WHERE a.in_mb")[0]
# old genres are the JSON dump's top 5; with a dump one week newer, the old ones should still be among all its genres
agree["genres_old_subset_of_dump"] = one("""
SELECT avg((list_has_all(string_split(coalesce(ga.all_genres, ''), '|'), string_split(o.genres, '|')))::INT)
FROM old o JOIN a USING (artist)
LEFT JOIN (SELECT artist, string_agg(genre, '|') AS all_genres FROM g GROUP BY 1) ga USING (artist)
WHERE a.in_mb AND o.genres IS NOT NULL""")[0]
agree["genres_top5_equal"] = one("""SELECT avg((ga.genres IS NOT DISTINCT FROM o.genres)::INT)
FROM old o JOIN a USING (artist) LEFT JOIN g_all ga USING (artist) WHERE a.in_mb""")[0]
n_old, n_mb = one("SELECT count(*), count(*) FILTER (WHERE in_mb) FROM a")
print(f"artists: {n_old:,}, found in the dump: {n_mb:,} ({n_mb / n_old:.2%})")
print("agreement with the old file before any time filter:", {k: round(v, 4) for k, v in agree.items()}, flush=True)
bad = [c for c in ("type", "area", "begin_year") if agree[c] < 0.95]
if n_mb / n_old < 0.95 or bad:
    sys.exit(f"the dump does not match the old file ({bad or 'few artists found'}); check the kg02 / kg08 tables")
if agree["genres_old_subset_of_dump"] < 0.90:
    sys.exit("fewer than 90% of the old genre lists are found in artist_tag; check the kg08 tag tables")

# 2. the strict values per split
sel = ["a.artist", "a.in_mb"]
for s, cut in CUTS.items():
    ok = f"(a.in_mb AND (a.last_updated IS NULL OR a.last_updated < TIMESTAMPTZ '{cut}'))"
    tag_ok = f"last_updated IS NULL OR last_updated < TIMESTAMPTZ '{cut}'"
    con.execute(f"CREATE TABLE g_{s} AS {genres(tag_ok)}")
    sel += [f"{ok} AS row_ok_{s}", f"CASE WHEN {ok} THEN a.type END AS type_{s}",
            f"CASE WHEN {ok} THEN a.area END AS area_{s}", f"CASE WHEN {ok} THEN a.begin_year END AS begin_year_{s}",
            f"coalesce(g_{s}.n_genres, 0)::INT AS n_genres_{s}", f"g_{s}.genres AS genres_{s}"]
joins = " ".join(f"LEFT JOIN g_{s} USING (artist)" for s in CUTS)
con.execute(f"CREATE TABLE strict AS SELECT {', '.join(sel)} FROM a {joins} ORDER BY a.artist")
assert one("SELECT count(*) FROM strict")[0] == n_old
con.execute(f"COPY strict TO '{OUT}' (FORMAT PARQUET, COMPRESSION ZSTD)")

# 3. how much is left: share of all artists with each attribute, old file vs strict
cover = {"old": dict(zip(("type", "area", "begin_year", "genres"), one(
    "SELECT avg((type IS NOT NULL)::INT), avg((area IS NOT NULL)::INT), avg((begin_year IS NOT NULL)::INT), "
    "avg((genres IS NOT NULL)::INT) FROM old")))}
for s in CUTS:
    cover[s] = dict(zip(("row_ok", "type", "area", "begin_year", "genres"), one(
        f"SELECT avg(row_ok_{s}::INT), avg((type_{s} IS NOT NULL)::INT), avg((area_{s} IS NOT NULL)::INT), "
        f"avg((begin_year_{s} IS NOT NULL)::INT), avg((genres_{s} IS NOT NULL)::INT) FROM strict")))
print("\nshare of artists with each attribute (all artists, not answers):")
print(f"{'':12s}" + "".join(f"{k:>12s}" for k in ("row_ok", "type", "area", "begin_year", "genres")))
for k, v in cover.items():
    print(f"{k:12s}" + "".join(f"{v[c]:>12.2%}" if c in v else f"{'':>12s}" for c in ("row_ok", "type", "area", "begin_year", "genres")))
src = {}
if os.path.exists(f"{MB}/attr_tables_source.json"):
    with open(f"{MB}/attr_tables_source.json", encoding="utf-8") as f:
        src = json.load(f)
os.makedirs(f"{ROOT}/reports", exist_ok=True)
with open(f"{ROOT}/reports/strict_attributes_build.json", "w", encoding="utf-8") as f:
    json.dump({"output": "data/inputs/kg/artist_attributes_strict.parquet", "cuts": CUTS, "artists": n_old,
               "found_in_dump": n_mb, "agreement_before_filter": agree, "coverage": cover, "sources": src},
              f, indent=2, ensure_ascii=False, default=str)
print(f"\nwrote {OUT} and reports/strict_attributes_build.json")
