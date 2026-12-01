"""fam01: build the probe set and its MusicBrainz ground truth for the LLM familiarity check.

Question this answers: of the cold artists in our questions, how many does the LLM actually know?
"Knows" is decided by checking the LLM's answers against MusicBrainz, not by the LLM's own claim.

Probe set (749 names: 599 cold, because one artist is in two questions, + 100 hot + 50 fake). It is chosen with the validation answers, so it lives in data/analysis/, never in data/inputs/:
  cold  200 validation questions (md5 order) -> each question's answer + 2 of its wrong options.
        A wrong option has the same 2024 listener count and plays quartile as its answer, so a familiarity gap
        between answers and wrong options would be a popularity shortcut that our matching does not remove.
  hot   100 hot artists: 40 with 23-99 listeners, 30 with 100-299, 30 with 300+. Most of these should come out known;
        if they do not, the probe is too strict.
  fake  50 invented names (first word of one cold artist + last word of another) that no MusicBrainz artist has.
        Measures how often the LLM claims to know an artist that does not exist.

Ground truth comes from all of MusicBrainz with no date filter: we test what the LLM remembers about the real world.
  type, country (artist area walked up the area hierarchy), begin year, genres,
  release titles credited to the artist, names of related artists (artist relations + artists credited together).

usage: python fam01_build_probe_set.py <root> <mb_raw_dir> <mb_parquet_dir> <area_json_lines> <mb_json_artists.parquet> [area_dump_name]
  mb_raw_dir       tab-separated tables from mbdump.tar.bz2 (kg02 leaves artist and release there)
  mb_parquet_dir   kg02 output (artist_credit_name, l_artist_artist, link, link_type)
  area_json_lines  mbdump/area from the MusicBrainz JSON dump area.tar.xz (34 MB)
"""
import json
import os
import sys
from collections import Counter, defaultdict

import duckdb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from famlib import COUNTRY_ALIASES, MB_TYPE, norm, unswap_sort_name  # noqa: E402

ROOT, RAW, MBP, AREA, MBJ = sys.argv[1:6]
AREA_DUMP = sys.argv[6] if len(sys.argv) > 6 else "MusicBrainz json-dumps 20261128-001001/area.tar.xz"
OUT = f"{ROOT}/data/analysis/llm_familiarity"
os.makedirs(OUT, exist_ok=True)
SEED, N_Q, N_NEG, N_FAKE = 2026, 200, 2, 50
HOT_BINS = [(23, 99, 40), (100, 299, 30), (300, 10**9, 30)]
SPECIAL = "(name = 'Various Artists' OR name LIKE '[%]')"
TAB = chr(9)

con = duckdb.connect()
con.execute("SET threads=2; SET memory_limit='5GB'; SET enable_progress_bar=false")


def tsv(table, cols):
    spec = "{" + ", ".join(f"'{c}': 'VARCHAR'" for c in cols.split()) + "}"
    return (f"read_csv('{RAW}/{table}', delim='{TAB}', header=false, quote='', escape='', nullstr='\\N', "
            f"columns={spec})")


# ---------- 1. cold probes: answer + 2 wrong options of 200 validation questions
con.execute(f"""CREATE TABLE q AS SELECT qid, candidates::VARCHAR[] AS candidates
                FROM read_json('{ROOT}/data/inputs/questions_val.jsonl')""")
con.execute(f"""CREATE TABLE a AS SELECT qid, positive::VARCHAR AS positive
                FROM read_json('{ROOT}/data/answer_key/answers_val.jsonl')""")
con.execute(f"CREATE TABLE qs AS SELECT qid FROM a ORDER BY md5('fam|{SEED}|' || qid) LIMIT {N_Q}")
con.execute(f"""CREATE TABLE pairs AS
    SELECT qid, positive AS artist, 'answer' AS role FROM a SEMI JOIN qs USING (qid)
    UNION ALL
    SELECT qid, cand AS artist, 'negative' AS role FROM (
        SELECT q.qid, unnest(q.candidates) AS cand, a.positive FROM q JOIN qs USING (qid) JOIN a USING (qid))
    WHERE cand <> positive
    QUALIFY row_number() OVER (PARTITION BY qid ORDER BY md5('fam-neg|{SEED}|' || qid || '|' || cand)) <= {N_NEG}""")

# ---------- 2. hot probes
con.execute(f"""CREATE TABLE pop AS SELECT artist::VARCHAR AS artist, name, listeners_2024, plays_2024, popularity_class
                FROM '{ROOT}/data/inputs/artist_popularity_2024.parquet'""")
hot_sql = " UNION ALL ".join(
    f"""(SELECT artist FROM pop WHERE popularity_class = 'hot' AND NOT {SPECIAL}
         AND listeners_2024 BETWEEN {lo} AND {hi} ORDER BY md5('fam-hot|{SEED}|' || artist) LIMIT {n})"""
    for lo, hi, n in HOT_BINS)
con.execute(f"CREATE TABLE hot AS {hot_sql}")
con.execute("""CREATE TABLE probe AS
    SELECT p.artist, 'cold' AS grp FROM (SELECT DISTINCT artist FROM pairs) p
    UNION ALL SELECT artist, 'hot' FROM hot""")

# ---------- 3. MusicBrainz artist names (all 3M): used for name ambiguity and to keep fake names fake
con.execute(f"""CREATE TABLE mbart AS SELECT id::BIGINT AS id, gid, name, sort_name, comment
                FROM {tsv('artist', 'id gid name sort_name begin_date_year begin_date_month begin_date_day end_date_year '
                                    'end_date_month end_date_day type area gender comment edits_pending last_updated ended '
                                    'begin_area end_area')}""")
name_count = Counter()
for (n,) in con.execute("SELECT name FROM mbart").fetchall():
    name_count[norm(n)] += 1
print(f"MusicBrainz artists: {sum(name_count.values()):,}, distinct normalised names: {len(name_count):,}")

# ---------- 4. fake names
pool = [r[0] for r in con.execute(f"""SELECT name FROM pop WHERE popularity_class = 'cold'
        AND regexp_full_match(name, '[A-Za-z]{{2,}}( [A-Za-z]{{2,}}){{1,2}}')
        ORDER BY md5('fam-fake|{SEED}|' || artist) LIMIT 4000""").fetchall()]
fakes, seen = [], set()
for i, n in enumerate(pool):
    first, last = n.split()[0], pool[(i * 7 + 3) % len(pool)].split()[-1]
    cand = f"{first} {last}"
    k = norm(cand)
    if first.lower() == last.lower() or k in seen or name_count.get(k, 0) > 0:
        continue
    seen.add(k)
    fakes.append(cand)
    if len(fakes) == N_FAKE:
        break

# ---------- 5. area hierarchy -> country code, and a lookup from country names (any language) to codes
areas = {}
with open(AREA, encoding="utf-8") as f:
    for line in f:
        d = json.loads(line)
        parents = [r["area"]["id"] for r in d.get("relations", [])
                   if r.get("target-type") == "area" and r.get("type") == "part of" and r.get("direction") == "backward"]
        areas[d["id"]] = (d["name"], d.get("type"), d.get("iso-3166-1-codes") or [], d.get("iso-3166-2-codes") or [],
                          parents, [x["name"] for x in d.get("aliases", [])], d.get("sort-name"))
memo = {}


def country_of(aid, depth=0):
    if aid is None or aid not in areas or depth > 12:
        return None
    if aid in memo:
        return memo[aid]
    _, _, iso1, iso2, parents, _, _ = areas[aid]
    code = iso1[0] if iso1 else (iso2[0].split("-")[0] if iso2 else None)
    if code and code.startswith("X"):
        code = None
    for p in parents:
        if code:
            break
        code = country_of(p, depth + 1)
    memo[aid] = code
    return code


lookup, code_name = {}, {}
# Countries first, then other areas that carry a country code themselves (Hong Kong, Puerto Rico, ...).
# Codes starting with X are MusicBrainz pseudo-areas (XE Europe, XW Worldwide): not a country, so not checkable.
for want_country in (True, False):
    for aid, (name, typ, iso1, iso2, parents, aliases, sort_name) in areas.items():
        if iso1 and not iso1[0].startswith("X") and (typ == "Country") == want_country:
            code_name.setdefault(iso1[0], name)
            for nm in [name, sort_name] + aliases:
                lookup.setdefault(norm(nm), iso1[0])
subdiv = defaultdict(set)
for aid, (name, typ, iso1, iso2, parents, aliases, sort_name) in areas.items():
    if typ == "Subdivision" and iso2:
        subdiv[norm(name)].add(iso2[0].split("-")[0])
for k, codes in subdiv.items():
    if k not in lookup and len(codes) == 1:
        lookup[k] = next(iter(codes))
for k, code in COUNTRY_ALIASES.items():
    lookup.setdefault(k, code)
con.execute("CREATE TABLE country_lookup (key VARCHAR, code VARCHAR, country_name VARCHAR)")
con.executemany("INSERT INTO country_lookup VALUES (?, ?, ?)", [(k, c, code_name.get(c)) for k, c in lookup.items() if k])

# ---------- 6. ground truth per probe artist
con.execute("CREATE TABLE pid AS SELECT m.id, m.gid FROM mbart m JOIN probe p ON m.gid = p.artist")
con.execute(f"""CREATE TABLE acn AS SELECT artist_credit, artist FROM '{MBP}/artist_credit_name.parquet'
                WHERE artist IN (SELECT id FROM pid)""")
con.execute(f"""CREATE TABLE titles AS
    SELECT DISTINCT pid.gid AS artist, r.name AS title
    FROM {tsv('release', 'id gid name artist_credit release_group status packaging language script barcode comment '
                         'edits_pending quality last_updated')} r
    JOIN acn ON acn.artist_credit = r.artist_credit::BIGINT
    JOIN pid ON pid.id = acn.artist""")
con.execute(f"""CREATE TABLE related AS
    WITH rel AS (
        SELECT pid.gid AS artist, CASE WHEN l.entity0 = pid.id THEN l.entity1 ELSE l.entity0 END AS other,
               lt.name AS how
        FROM '{MBP}/l_artist_artist.parquet' l
        JOIN pid ON pid.id = l.entity0 OR pid.id = l.entity1
        JOIN '{MBP}/link.parquet' k ON k.id = l.link
        JOIN '{MBP}/link_type.parquet' lt ON lt.id = k.link_type),
    cc AS (
        SELECT DISTINCT pid.gid AS artist, a2.artist AS other, 'credited together' AS how
        FROM acn JOIN pid ON pid.id = acn.artist
        JOIN '{MBP}/artist_credit_name.parquet' a2 ON a2.artist_credit = acn.artist_credit AND a2.artist <> acn.artist)
    SELECT r.artist, o.gid AS related_artist, o.name AS related_name, o.sort_name AS related_sort_name,
           string_agg(DISTINCT r.how, '; ') AS how
    FROM (SELECT * FROM rel UNION ALL SELECT * FROM cc) r JOIN mbart o ON o.id = r.other
    WHERE NOT (o.name = 'Various Artists' OR o.name LIKE '[%]') AND o.gid <> r.artist
    GROUP BY ALL""")

mbj = {r[0]: r[1:] for r in con.execute(f"""SELECT id, type, area_id, area_name, begin_year, genres
                                           FROM '{MBJ}' WHERE id IN (SELECT artist FROM probe)""").fetchall()}
info = {r[0]: r[1:] for r in con.execute("""SELECT p.artist, p.grp, coalesce(pop.name, m.name), pop.listeners_2024,
                                                  pop.plays_2024, m.comment
                                           FROM probe p LEFT JOIN pop USING (artist) LEFT JOIN mbart m ON m.gid = p.artist
                                           """).fetchall()}
n_titles = dict(con.execute("SELECT artist, count(*) FROM titles GROUP BY 1").fetchall())
n_related = dict(con.execute("SELECT artist, count(*) FROM related GROUP BY 1").fetchall())
roles = defaultdict(Counter)
for art, role in con.execute("SELECT artist, role FROM pairs").fetchall():
    roles[art][role] += 1

truth_rows, probe_rows = [], []
for art, (grp, name, lis, plays, comment) in info.items():
    typ, area_id, area_name, begin_year, genres = mbj.get(art, (None, None, None, None, None))
    code = country_of(area_id)
    truth_rows.append((art, name, typ, MB_TYPE.get(typ), code, code_name.get(code), area_name, begin_year,
                       genres, n_titles.get(art, 0), n_related.get(art, 0), name_count.get(norm(name), 0), comment))
    probe_rows.append((f"m:{art}", grp, art, name, lis, plays, roles[art]["answer"], roles[art]["negative"]))
for i, n in enumerate(fakes):
    probe_rows.append((f"f:{i:02d}", "fake", None, n, None, None, 0, 0))

con.execute("""CREATE TABLE truth (artist VARCHAR, name VARCHAR, mb_type VARCHAR, type_norm VARCHAR, country_code VARCHAR,
               country_name VARCHAR, area_name VARCHAR, begin_year INT, genres VARCHAR, n_titles INT, n_related INT,
               same_name_artists INT, mb_comment VARCHAR)""")
con.executemany("INSERT INTO truth VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", truth_rows)
con.execute("""CREATE TABLE probe_artists (probe_id VARCHAR, grp VARCHAR, artist VARCHAR, name VARCHAR,
               listeners_2024 INT, plays_2024 BIGINT, n_as_answer INT, n_as_negative INT)""")
con.executemany("INSERT INTO probe_artists VALUES (?,?,?,?,?,?,?,?)", probe_rows)

for t, order in [("probe_artists", "probe_id"), ("pairs", "qid, role, artist"), ("truth", "artist"),
                 ("titles", "artist, title"), ("related", "artist, related_name"), ("country_lookup", "key")]:
    name = {"pairs": "probe_pairs", "titles": "truth_titles", "related": "truth_related"}.get(t, t)
    con.execute(f"COPY (SELECT * FROM {t} ORDER BY {order}) TO '{OUT}/{name}.parquet' (FORMAT PARQUET, COMPRESSION ZSTD)")

# ---------- 7. summary + manifest
s = con.execute("""SELECT grp, count(*), count(*) FILTER (WHERE n_titles > 0), count(*) FILTER (WHERE n_related > 0),
                          count(*) FILTER (WHERE country_code IS NOT NULL), count(*) FILTER (WHERE begin_year IS NOT NULL),
                          count(*) FILTER (WHERE type_norm IS NOT NULL), count(*) FILTER (WHERE same_name_artists > 1)
                   FROM truth JOIN probe_artists USING (artist) GROUP BY 1 ORDER BY 1""").fetchall()
print("group  n  has_titles  has_related  has_country  has_year  has_type  ambiguous_name")
for row in s:
    print("  ".join(str(x) for x in row))
print(f"fake names: {len(fakes)} e.g. {fakes[:6]}")
n_pairs, n_qs = con.execute("SELECT count(*), count(DISTINCT qid) FROM pairs").fetchone()
n_cold = con.execute("SELECT count(*) FROM probe WHERE grp = 'cold'").fetchone()[0]
print(f"question-artist pairs: {n_pairs} from {n_qs} questions; distinct cold artists: {n_cold}")

mpath = f"{ROOT}/config/manifest.json"
with open(mpath, encoding="utf-8") as f:
    manifest = json.load(f)
manifest["llm_familiarity"] = {
    "purpose": "share of cold candidate artists the LLM knows; 'knows' = verified against MusicBrainz",
    "probe_set": {"cold": f"{N_Q} validation questions (md5 order, seed {SEED}): answer + {N_NEG} wrong options each",
                  "hot": {f"{lo}-{hi if hi < 10**9 else 'max'} listeners": n for lo, hi, n in HOT_BINS},
                  "fake": f"{N_FAKE} invented names absent from MusicBrainz",
                  "location": "data/analysis/llm_familiarity/ (answer-derived: methods must not read it)"},
    "ground_truth": "all of MusicBrainz, no date filter: type, country, begin year, genres, release titles, related artists",
    "verified_known": "the LLM names >= 1 real release title (not generic, not the artist's own name) "
                      "or >= 1 really related artist",
    "area_dump": AREA_DUMP,
}
with open(mpath, "w", encoding="utf-8") as f:
    json.dump(manifest, f, ensure_ascii=False, indent=2)
print(f"wrote {OUT}")
