"""kg08: extract the MusicBrainz tables that time-filtered artist attributes need, into small parquet files.

Why: type, area, birth / formation year and genres in data/inputs/kg/artist_attributes.parquet come from the artist JSON
dump and have no time stamps (README section 7, known issue 5). The PostgreSQL dumps do have them:
  artist.last_updated      when the artist row (type, area, dates, name, ...) was last edited. Already in
                           work/mbparq/artist.parquet (kg02), so it is not extracted again here.
  artist_tag.last_updated  when the vote count of one tag on one artist last changed. Genres are the tags whose name is
                           in the genre table.
Tables extracted here
  core dump     mbdump.tar.bz2 of fullexport 20261128-002205, the dump the KG was built from: area, artist_type, genre
  derived dump  mbdump-derived.tar.bz2 of fullexport 20261205-002220: tag, artist_tag. The 20261128 derived dump had
                already been deleted from the server (it keeps only the newest two). A row last edited before the cut
                (2025-01-01 / 2025-07-01) is the same in both dumps unless it was edited or deleted in the week between
                them; an edited row fails the strict filter anyway, so the newer dump can only drop a few more rows.
The derived dump is read first (it is small). If a table is not where expected, the other archive is searched too.
Each table's column count and a few value formats are checked, so a schema change stops the script instead of shifting
columns silently.
usage: python kg08_mb_attr_tables.py <mbdump.tar.bz2> <mbdump-derived.tar.bz2> <raw_dir> <out_dir>
  e.g. python scripts/kg08_mb_attr_tables.py work/mbdump.tar.bz2 work/mbderived/20261205-002220/mbdump-derived.tar.bz2 work/mbraw work/mbparq
outputs: <out_dir>/area.parquet, artist_type.parquet, genre.parquet, tag.parquet, artist_tag.parquet, attr_tables_source.json
"""
import json, os, shutil, sys, tarfile, time
import duckdb
import indexed_bzip2

CORE, DERIVED, RAW, OUT = [a.replace("\\", "/") for a in sys.argv[1:5]]
os.makedirs(OUT, exist_ok=True)
os.makedirs(f"{RAW}/mbdump", exist_ok=True)

# column order of musicbrainz-server admin/sql/CreateTables.sql
COLS = {
    "area": "id gid name type edits_pending last_updated begin_date_year begin_date_month begin_date_day "
            "end_date_year end_date_month end_date_day ended comment",
    "artist_type": "id name parent child_order description gid",
    "genre": "id gid name comment edits_pending last_updated",
    "tag": "id name ref_count",
    "artist_tag": "artist tag count last_updated",
}
KEEP = {
    "area": "id::BIGINT AS id, gid, name, TRY_CAST(type AS INT) AS type",
    "artist_type": "id::INT AS id, name, TRY_CAST(parent AS INT) AS parent",
    "genre": "id::BIGINT AS id, gid, name",
    "tag": "id::BIGINT AS id, name, ref_count::BIGINT AS ref_count",
    "artist_tag": "artist::BIGINT AS artist, tag::BIGINT AS tag, count::INT AS count, "
                  "TRY_CAST(last_updated AS TIMESTAMPTZ) AS last_updated",
}
# (column, format) that must hold for >= 99% of the non-empty values: catches a wrong column order
UUID = "regexp_full_match({c}, '[0-9a-f]{{8}}-[0-9a-f]{{4}}-[0-9a-f]{{4}}-[0-9a-f]{{4}}-[0-9a-f]{{12}}')"
TEST = {"uuid": UUID, "int": "TRY_CAST({c} AS BIGINT) IS NOT NULL", "ts": "TRY_CAST({c} AS TIMESTAMPTZ) IS NOT NULL"}
CHECK = {
    "area": [("id", "int"), ("gid", "uuid"), ("last_updated", "ts")],
    "artist_type": [("id", "int"), ("gid", "uuid")],
    "genre": [("id", "int"), ("gid", "uuid"), ("last_updated", "ts")],
    "tag": [("id", "int"), ("ref_count", "int")],
    "artist_tag": [("artist", "int"), ("tag", "int"), ("count", "int"), ("last_updated", "ts")],
}
META = ("TIMESTAMP", "SCHEMA_SEQUENCE", "REPLICATION_SEQUENCE")


def extract(archive, tables):
    """copy the wanted tables out of one archive; stop as soon as all are found. -> (found, metadata files)"""
    need, found, meta = {f"mbdump/{t}" for t in tables}, set(), {}
    t0 = time.time()
    print(f"reading {archive} for {sorted(tables)}", flush=True)
    with indexed_bzip2.open(archive, parallelization=os.cpu_count()) as bz:
        tf = tarfile.open(fileobj=bz, mode="r|")
        for m in tf:
            base = os.path.basename(m.name)
            if m.isfile() and base in META and base not in meta:
                with tf.extractfile(m) as f:
                    meta[base] = f.read().decode("utf-8", "replace").strip()
            elif m.name in need:
                with tf.extractfile(m) as src, open(f"{RAW}/{m.name}", "wb") as dst:
                    shutil.copyfileobj(src, dst, 16 << 20)
                need.discard(m.name)
                found.add(base)
                print(f"  extracted {m.name} ({m.size / 1e6:.0f} MB, {time.time() - t0:.0f} s), {len(need)} left", flush=True)
                if not need:
                    break
    return found, meta


# derived first: it is small, so reading it to the end costs little if a table is not in it
want_derived = {"tag", "artist_tag"}
got_d, meta_d = extract(DERIVED, want_derived | {"genre"})
left = (want_derived | {"area", "artist_type", "genre"}) - got_d
got_c, meta_c = extract(CORE, left)
missing = left - got_c
if missing:
    sys.exit(f"tables not found in either archive: {sorted(missing)}")
where = {t: ("derived" if t in got_d else "core") for t in COLS}
print("source of each table:", where, flush=True)
if meta_c.get("SCHEMA_SEQUENCE") != meta_d.get("SCHEMA_SEQUENCE"):
    print(f"WARNING: schema differs between the dumps: core {meta_c.get('SCHEMA_SEQUENCE')}, "
          f"derived {meta_d.get('SCHEMA_SEQUENCE')}. The column checks below still apply.", flush=True)

con = duckdb.connect()
con.execute("SET enable_progress_bar=false; SET memory_limit='5GB'; SET threads=2")
TAB = chr(9)
rows = {}
for t, cols in COLS.items():
    cols = cols.split()
    path = f"{RAW}/mbdump/{t}"
    with open(path, encoding="utf-8", errors="replace") as f:
        first = f.readline()
    n = first.count(TAB) + 1
    if n != len(cols):
        sys.exit(f"{t}: the file has {n} columns but COLS lists {len(cols)} ({' '.join(cols)}).\n"
                 f"first line: {first[:300]!r}\nUpdate COLS from musicbrainz-server admin/sql/CreateTables.sql "
                 f"for schema {(meta_d if where[t] == 'derived' else meta_c).get('SCHEMA_SEQUENCE')}.")
    spec = "{" + ", ".join(f"'{c}': 'VARCHAR'" for c in cols) + "}"
    src = (f"read_csv('{path}', delim='{TAB}', header=false, quote='', escape='', nullstr='\\N', "
           f"columns={spec}, parallel=true)")
    for c, kind in CHECK[t]:
        ok, nonnull = con.execute(f"SELECT avg(({TEST[kind].format(c=c)})::INT), count({c}) FROM {src} "
                                  f"WHERE {c} IS NOT NULL").fetchone()
        if not nonnull or ok < 0.99:
            sys.exit(f"{t}.{c}: only {ok or 0:.1%} of {nonnull:,} values look like {kind}; the column order in COLS "
                     f"is probably wrong. first line: {first[:300]!r}")
    con.execute(f"COPY (SELECT {KEEP[t]} FROM {src}) TO '{OUT}/{t}.parquet' (FORMAT PARQUET, COMPRESSION ZSTD)")
    rows[t] = con.execute(f"SELECT count(*) FROM '{OUT}/{t}.parquet'").fetchone()[0]
    print(f"{t:12s} {rows[t]:>12,} rows  (from the {where[t]} dump)", flush=True)

lu = con.execute(f"SELECT min(last_updated), max(last_updated), avg((last_updated IS NULL)::INT) "
                 f"FROM '{OUT}/artist_tag.parquet'").fetchone()
print(f"artist_tag.last_updated: {lu[0]} .. {lu[1]}, empty {lu[2]:.2%}", flush=True)
info = {"core": {"file": CORE, **meta_c}, "derived": {"file": DERIVED, **meta_d}, "table_source": where, "rows": rows,
        "artist_tag_last_updated": {"min": str(lu[0]), "max": str(lu[1]), "share_empty": round(lu[2], 6)}}
with open(f"{OUT}/attr_tables_source.json", "w", encoding="utf-8") as f:
    json.dump(info, f, indent=2, ensure_ascii=False)
print(json.dumps(info, indent=2, ensure_ascii=False))
