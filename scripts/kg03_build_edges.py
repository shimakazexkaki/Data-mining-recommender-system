"""kg03: build the KG edge tables and the artist attribute table.

Edges (both directions stored, so a path search can walk either way):
  data/inputs/kg/edges_artist/*.parquet  src, dst, rel, rel_detail, phrase, begin_year, ok_date, ok_strict, source
      rel: member_of (member of band, subgroup, is person, founder, rename, ...)
           collaboration (collaboration, supporting musician, tribute)
           co_credited (two artists credited on the same track that someone listened to in lookback/2024; from ListenBrainz)
           other (teacher, family, ...)
  data/inputs/kg/edges_label/*.parquet   artist, label, rel (released_on | label_relation), rel_detail, phrase, n_releases_*, ok_date, ok_strict
  data/inputs/kg/labels.parquet         label, name, n_artists_date, n_artists_strict (label size, for hub filtering)
  data/inputs/kg/nodes/*.parquet         id, name, kind (artist | label) for every node that appears in an edge (names for path text)
  data/inputs/kg/artist_attributes.parquet  attributes for every artist in artist_popularity_2024 (methods read this);
                                           top labels and edge counts use the strict time filter (the main KG)
  data/interim/kg_degree.parquet        artist, kg_edges (for the KG-rich fairness check in 05)
Time filter, two strengths, each for two cut dates:
  ok_date   : the relation's begin date (if any) and the release date are before the cut;
              undated releases count only if their MusicBrainz row was last edited before the cut
  ok_strict : ok_date AND the MusicBrainz row itself was last edited before the cut
              (drops everything added to MusicBrainz after the cut, at the cost of some old rows edited later)
  ok_date / ok_strict          cut 2025-07-01 = start of TEST       (used for test; unchanged from the first build)
  ok_date_val / ok_strict_val  cut 2025-01-01 = start of VALIDATION (used for validation, so validation paths cannot
                               contain relations added to MusicBrainz while the validation answers were being heard)
  The *_val columns are appended at the end of every table, so all earlier columns stay exactly as before.
  edges_label also gets n_releases_date_val / n_releases_strict_val, labels gets n_artists_date_val /
  n_artists_strict_val (label size for the validation hub filter), artist_attributes gets top_labels_val.
Excluded: special-purpose artists (Various Artists, [unknown], ...) and special labels ([no label], ...).
usage: python kg03_build_edges.py <mb_parquet_dir> <mb_json_artists.parquet> <base.duckdb> <agg_dir> <root>
       python kg03_build_edges.py <mb_parquet_dir> <mb_json_artists.parquet> reuse - <root>
  "reuse" (instead of base.duckdb and agg_dir) takes the co-credit edges from the current
  data/inputs/kg/edges_artist/ (source = listenbrainz_history) instead of rebuilding them from the ListenBrainz files.
  They come only from listens before 2025, so both cuts keep all of them, and the rebuilt rows are identical.
"""
import glob, os, sys, tempfile
import duckdb

MB, MBJ, BASE, AGG_DIR, ROOT = [a.replace("\\", "/") for a in sys.argv[1:6]]  # Windows paths work inside SQL too
REUSE_COCREDIT = BASE == "reuse"
KG, INTERIM = f"{ROOT}/data/inputs/kg", f"{ROOT}/data/interim"
os.makedirs(KG, exist_ok=True)
os.makedirs(INTERIM, exist_ok=True)
con = duckdb.connect()
con.execute("SET enable_progress_bar=false; SET memory_limit='5GB'; SET threads=2; SET preserve_insertion_order=false; "
            f"SET temp_directory='{os.path.join(tempfile.gettempdir(), 'duckdb_kg')}'".replace("\\", "/"))
CUT = "TIMESTAMPTZ '2025-07-01 00:00:00+00'"       # start of test
CUT_VAL = "TIMESTAMPTZ '2025-01-01 00:00:00+00'"   # start of validation
for t in ["artist", "label", "release", "release_label", "release_country", "release_unknown_country", "artist_credit_name",
          "l_artist_artist", "l_artist_label", "link", "link_type"]:
    con.execute(f"CREATE VIEW {t} AS SELECT * FROM read_parquet('{MB}/{t}.parquet')")
con.execute("""CREATE TABLE art AS SELECT id, gid, name,
                 (name = 'Various Artists' OR (name LIKE '[%' AND name LIKE '%]')) AS special FROM artist""")
con.execute("""CREATE TABLE lab AS SELECT id, gid, name, (name LIKE '[%' AND name LIKE '%]') AS special FROM label""")
# phrases without MusicBrainz's {attribute} placeholders
con.execute(r"""CREATE TABLE lt AS SELECT id, entity_type0, entity_type1, name,
                 trim(regexp_replace(regexp_replace(link_phrase, '\{[^}]*\}', '', 'g'), '\s+', ' ', 'g')) AS fwd,
                 trim(regexp_replace(regexp_replace(reverse_link_phrase, '\{[^}]*\}', '', 'g'), '\s+', ' ', 'g')) AS rev
               FROM link_type""")
MEMBER = "('member of band', 'subgroup', 'is person', 'founder', 'artist rename', 'conductor position', 'artistic director')"
COLLAB = "('collaboration', 'supporting musician', 'vocal supporting musician', 'instrumental supporting musician', 'tribute')"
DATE_OK = "(k.begin_y IS NULL OR k.begin_y < 2025 OR (k.begin_y = 2025 AND k.begin_m IS NOT NULL AND k.begin_m < 7))"
DATE_OK_VAL = "(k.begin_y IS NULL OR k.begin_y < 2025)"

# ---- artist-artist relations from MusicBrainz (both directions)
con.execute(f"""CREATE TABLE mb_aa AS
SELECT a0.gid AS e0, a1.gid AS e1, lt.name AS rel_detail, lt.fwd, lt.rev, k.begin_y,
       CASE WHEN lt.name IN {MEMBER} THEN 'member_of' WHEN lt.name IN {COLLAB} THEN 'collaboration' ELSE 'other' END AS rel,
       {DATE_OK} AS ok_date,
       {DATE_OK} AND (l.last_updated IS NULL OR l.last_updated < {CUT}) AS ok_strict,
       {DATE_OK_VAL} AS ok_date_val,
       {DATE_OK_VAL} AND (l.last_updated IS NULL OR l.last_updated < {CUT_VAL}) AS ok_strict_val
FROM l_artist_artist l JOIN link k ON k.id = l.link JOIN lt ON lt.id = k.link_type
JOIN art a0 ON a0.id = l.entity0 JOIN art a1 ON a1.id = l.entity1
WHERE NOT a0.special AND NOT a1.special AND a0.gid <> a1.gid""")
# ---- co-credits heard in lookback/2024 (ListenBrainz)
if REUSE_COCREDIT:  # read now: the old edge files are replaced further down
    con.execute(f"""CREATE TABLE cocredit AS SELECT DISTINCT src AS a, dst AS b
        FROM read_parquet('{KG}/edges_artist/*.parquet') WHERE source = 'listenbrainz_history'""")
    print("co-credit edges reused from data/inputs/kg/edges_artist:", con.execute("SELECT count(*) FROM cocredit").fetchone()[0], flush=True)
else:
    con.execute(f"ATTACH '{BASE}' AS base (READ_ONLY)")
    con.execute(f"""CREATE TABLE cocredit AS
WITH cr AS (SELECT DISTINCT artist_credit_id FROM read_parquet('{AGG_DIR}/*.agg.parquet') WHERE period <= 1),
ex AS (SELECT c.artist_credit_id, unnest(string_split(c.mbids, ',')) AS x
       FROM base.cmap c JOIN cr USING (artist_credit_id) WHERE c.n_artists >= 2)
SELECT DISTINCT e1.x AS a, e2.x AS b FROM ex e1 JOIN ex e2 USING (artist_credit_id) WHERE e1.x <> e2.x""")
# readable phrases in both directions (MusicBrainz's reverse phrases are mostly plural nouns such as "members")
PHR = {"member of band": ("member of", "has member"), "collaboration": ("collaborator on", "has collaborator"),
       "is person": ("performs as", "performance name of"), "subgroup": ("subgroup of", "has subgroup"),
       "founder": ("founded", "founded by"), "artist rename": ("renamed into", "renamed from"),
       "supporting musician": ("supporting musician for", "supported by"),
       "vocal supporting musician": ("supporting vocalist for", "supported by vocalist"),
       "instrumental supporting musician": ("supporting instrumentalist for", "supported by instrumentalist"),
       "tribute": ("tribute to", "has tribute act"), "teacher": ("teacher of", "student of"), "parent": ("parent of", "child of"),
       "sibling": ("sibling of", "sibling of"), "married": ("married to", "married to"),
       "conductor position": ("conductor for", "has conductor"), "artistic director": ("artistic director for", "has artistic director")}
fwd_case = "CASE rel_detail " + " ".join(f"WHEN '{k}' THEN '{v[0]}'" for k, v in PHR.items()) + " ELSE coalesce(nullif(fwd, ''), rel_detail) END"
rev_case = "CASE rel_detail " + " ".join(f"WHEN '{k}' THEN '{v[1]}'" for k, v in PHR.items()) + " ELSE coalesce(nullif(rev, ''), rel_detail) END"
con.execute(f"""CREATE TABLE edges_artist AS
SELECT e0 AS src, e1 AS dst, rel, rel_detail, {fwd_case} AS phrase, begin_y AS begin_year,
       ok_date, ok_strict, 'musicbrainz' AS source, ok_date_val, ok_strict_val FROM mb_aa
UNION ALL
SELECT e1, e0, rel, rel_detail, {rev_case}, begin_y, ok_date, ok_strict, 'musicbrainz', ok_date_val, ok_strict_val FROM mb_aa
UNION ALL
SELECT c.a, c.b, 'co_credited', 'credited together on a track', 'co-credited with', NULL, true, true, 'listenbrainz_history', true, true
FROM cocredit c WHERE c.a NOT IN (SELECT gid FROM art WHERE special) AND c.b NOT IN (SELECT gid FROM art WHERE special)""")

# ---- artist -> label via releases (earliest release event decides the date)
con.execute("""CREATE TABLE rel_date AS
SELECT release, bool_or(y < 2025 OR (y = 2025 AND m IS NOT NULL AND m < 7)) AS before_cut, bool_or(y < 2025) AS before_val,
       min(y) AS first_y
FROM (SELECT release, y, m FROM release_country UNION ALL SELECT release, y, m FROM release_unknown_country)
WHERE y IS NOT NULL GROUP BY 1""")
con.execute(f"""CREATE TABLE rel_ok AS
SELECT r.id AS release, r.artist_credit, d.first_y,
       (coalesce(d.before_cut, false) OR (d.release IS NULL AND (r.last_updated IS NULL OR r.last_updated < {CUT}))) AS ok_date,
       (r.last_updated IS NULL OR r.last_updated < {CUT}) AS row_old,
       (coalesce(d.before_val, false) OR (d.release IS NULL AND (r.last_updated IS NULL OR r.last_updated < {CUT_VAL}))) AS ok_date_val,
       (r.last_updated IS NULL OR r.last_updated < {CUT_VAL}) AS row_old_val
FROM release r LEFT JOIN rel_date d ON d.release = r.id""")
con.execute(f"""CREATE TABLE released_on AS
SELECT a.gid AS artist, lb.gid AS label,
       count(DISTINCT ro.release) FILTER (WHERE ro.ok_date) AS n_releases_date,
       count(DISTINCT ro.release) FILTER (WHERE ro.ok_date AND ro.row_old AND (rl.last_updated IS NULL OR rl.last_updated < {CUT})) AS n_releases_strict,
       min(ro.first_y) AS first_year,
       count(DISTINCT ro.release) FILTER (WHERE ro.ok_date_val) AS n_releases_date_val,
       count(DISTINCT ro.release) FILTER (WHERE ro.ok_date_val AND ro.row_old_val AND (rl.last_updated IS NULL OR rl.last_updated < {CUT_VAL})) AS n_releases_strict_val
FROM release_label rl JOIN rel_ok ro USING (release) JOIN artist_credit_name acn ON acn.artist_credit = ro.artist_credit
JOIN art a ON a.id = acn.artist JOIN lab lb ON lb.id = rl.label
WHERE NOT a.special AND NOT lb.special GROUP BY 1, 2""")
con.execute(f"""CREATE TABLE edges_label AS
SELECT artist, label, 'released_on' AS rel, 'released on' AS rel_detail, 'released on' AS phrase, n_releases_date, n_releases_strict, first_year,
       n_releases_date > 0 AS ok_date, n_releases_strict > 0 AS ok_strict, 'musicbrainz_releases' AS source,
       n_releases_date_val, n_releases_strict_val, n_releases_date_val > 0 AS ok_date_val, n_releases_strict_val > 0 AS ok_strict_val
FROM released_on WHERE n_releases_date > 0
UNION ALL
SELECT a.gid, lb.gid, 'label_relation', lt.name, coalesce(nullif(lt.fwd, ''), lt.name), NULL, NULL, k.begin_y, {DATE_OK},
       {DATE_OK} AND (l.last_updated IS NULL OR l.last_updated < {CUT}), 'musicbrainz_relationship',
       NULL, NULL, {DATE_OK_VAL}, {DATE_OK_VAL} AND (l.last_updated IS NULL OR l.last_updated < {CUT_VAL})
FROM l_artist_label l JOIN link k ON k.id = l.link JOIN lt ON lt.id = k.link_type
JOIN art a ON a.id = l.entity0 JOIN lab lb ON lb.id = l.entity1 WHERE NOT a.special AND NOT lb.special""")
con.execute("""CREATE TABLE labels AS
SELECT lb.gid AS label, lb.name,
       count(DISTINCT e.artist) FILTER (WHERE e.ok_date) AS n_artists_date,
       count(DISTINCT e.artist) FILTER (WHERE e.ok_strict) AS n_artists_strict,
       count(DISTINCT e.artist) FILTER (WHERE e.ok_date_val) AS n_artists_date_val,
       count(DISTINCT e.artist) FILTER (WHERE e.ok_strict_val) AS n_artists_strict_val
FROM edges_label e JOIN lab lb ON lb.gid = e.label GROUP BY 1, 2""")

# ---- attributes for every artist methods may see (candidates and liked artists)
con.execute(f"CREATE VIEW pop AS SELECT * FROM read_parquet('{ROOT}/data/inputs/artist_popularity_2024.parquet')")
con.execute(f"""CREATE TABLE attrs AS
WITH top_labels AS (
  SELECT artist, string_agg(name, ' | ' ORDER BY n DESC, name) AS labels FROM (
    SELECT e.artist, l.name, e.n_releases_strict AS n,
           row_number() OVER (PARTITION BY e.artist ORDER BY e.n_releases_strict DESC, l.name) AS r
    FROM edges_label e JOIN labels l USING (label) WHERE e.rel = 'released_on' AND e.ok_strict) WHERE r <= 3 GROUP BY 1),
top_labels_val AS (
  SELECT artist, string_agg(name, ' | ' ORDER BY n DESC, name) AS labels FROM (
    SELECT e.artist, l.name, e.n_releases_strict_val AS n,
           row_number() OVER (PARTITION BY e.artist ORDER BY e.n_releases_strict_val DESC, l.name) AS r
    FROM edges_label e JOIN labels l USING (label) WHERE e.rel = 'released_on' AND e.ok_strict_val) WHERE r <= 3 GROUP BY 1),
deg AS (SELECT src AS artist, count(*) FILTER (WHERE ok_strict) AS n_artist_edges FROM edges_artist GROUP BY 1),
ldeg AS (SELECT artist, count(*) FILTER (WHERE ok_strict) AS n_label_edges FROM edges_label GROUP BY 1)
SELECT p.artist, p.name, j.type, j.area_name AS area, j.begin_year, nullif(j.genres, '') AS genres, t.labels AS top_labels,
       coalesce(d.n_artist_edges, 0)::INT AS n_artist_edges, coalesce(ld.n_label_edges, 0)::INT AS n_label_edges,
       tv.labels AS top_labels_val
FROM pop p LEFT JOIN read_parquet('{MBJ}') j ON j.id = p.artist LEFT JOIN top_labels t ON t.artist = p.artist
LEFT JOIN top_labels_val tv ON tv.artist = p.artist
LEFT JOIN deg d ON d.artist = p.artist LEFT JOIN ldeg ld ON ld.artist = p.artist""")

opt = "(FORMAT PARQUET, COMPRESSION ZSTD)"


def copy_dir(select, name):
    """big tables are written as a folder of files under 25 MB each (read the whole folder: read_parquet('dir/*.parquet'))"""
    d = f"{KG}/{name}"
    os.makedirs(d, exist_ok=True)
    for f in glob.glob(f"{d}/*.parquet"):
        os.remove(f)
    con.execute(f"COPY ({select}) TO '{d}' (FORMAT PARQUET, COMPRESSION ZSTD, FILE_SIZE_BYTES '15MB', OVERWRITE_OR_IGNORE true)")

copy_dir("SELECT * FROM edges_artist ORDER BY src, rel, dst", "edges_artist")
copy_dir("SELECT * FROM edges_label ORDER BY artist, label", "edges_label")
con.execute(f"COPY (SELECT * FROM labels ORDER BY label) TO '{KG}/labels.parquet' {opt}")
copy_dir("""
  SELECT a.gid AS id, a.name, 'artist' AS kind FROM art a
  WHERE a.gid IN (SELECT src FROM edges_artist UNION SELECT dst FROM edges_artist UNION SELECT artist FROM edges_label)
  UNION ALL SELECT label, name, 'label' FROM labels""", "nodes")
con.execute(f"COPY (SELECT * FROM attrs ORDER BY artist) TO '{KG}/artist_attributes.parquet' {opt}")
con.execute(f"COPY (SELECT artist, n_artist_edges + n_label_edges AS kg_edges FROM attrs) TO '{INTERIM}/kg_degree.parquet' {opt}")
for t in ["edges_artist", "edges_label", "labels", "attrs"]:
    print(t, con.execute(f"SELECT count(*) FROM {t}").fetchone()[0], flush=True)
print("rel, rows, share ok_date, ok_strict, ok_date_val, ok_strict_val")
print(con.execute("SELECT rel, count(*), round(avg(ok_date::INT), 4), round(avg(ok_strict::INT), 4), round(avg(ok_date_val::INT), 4), "
                  "round(avg(ok_strict_val::INT), 4) FROM edges_artist GROUP BY 1 ORDER BY 2 DESC").fetchall())
print(con.execute("SELECT rel, count(*), round(avg(ok_date::INT), 4), round(avg(ok_strict::INT), 4), round(avg(ok_date_val::INT), 4), "
                  "round(avg(ok_strict_val::INT), 4) FROM edges_label GROUP BY 1").fetchall())
