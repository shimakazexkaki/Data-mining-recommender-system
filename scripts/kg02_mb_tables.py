"""kg02: convert the MusicBrainz PostgreSQL dump tables we need (tab-separated text) into small parquet files.

Why this dump: it is 7 GB instead of the 22 GB JSON release dump, it has release dates and labels as plain
tables, and every relationship row carries last_updated (when it was last edited in MusicBrainz).
Steps:
  1. download mbdump.tar.bz2 with download_ranges.py (chunked, survives connection resets) and check its SHA256
  2. this script reads the archive with parallel bzip2, extracts only the 11 tables below, and stops as soon as
     it has all of them (the huge track/work tables come later in the archive and are never decompressed)
  3. converts each table to parquet with only the columns we use
Column orders follow musicbrainz-server admin/sql/CreateTables.sql; the script checks the column count.
usage: python kg02_mb_tables.py <mbdump.tar.bz2> <raw_dir> <out_dir>
"""
import os, shutil, sys, tarfile
import duckdb
import indexed_bzip2

ARCHIVE, RAW, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(OUT, exist_ok=True)
os.makedirs(f"{RAW}/mbdump", exist_ok=True)
COLS = {
    "artist": "id gid name sort_name begin_date_year begin_date_month begin_date_day end_date_year end_date_month end_date_day "
              "type area gender comment edits_pending last_updated ended begin_area end_area",
    "label": "id gid name begin_date_year begin_date_month begin_date_day end_date_year end_date_month end_date_day "
             "label_code type area comment edits_pending last_updated ended",
    "release": "id gid name artist_credit release_group status packaging language script barcode comment edits_pending quality last_updated",
    "release_label": "id release label catalog_number last_updated",
    "release_country": "release country date_year date_month date_day",
    "release_unknown_country": "release date_year date_month date_day",
    "artist_credit_name": "artist_credit position artist name join_phrase",
    "l_artist_artist": "id link entity0 entity1 edits_pending last_updated link_order entity0_credit entity1_credit",
    "l_artist_label": "id link entity0 entity1 edits_pending last_updated link_order entity0_credit entity1_credit",
    "link": "id link_type begin_date_year begin_date_month begin_date_day end_date_year end_date_month end_date_day attribute_count created ended",
    "link_type": "id parent child_order gid entity_type0 entity_type1 name description link_phrase reverse_link_phrase long_link_phrase "
                 "last_updated is_deprecated has_dates entity0_cardinality entity1_cardinality",
}
TS = "TRY_CAST(last_updated AS TIMESTAMPTZ) AS last_updated"
KEEP = {
    "artist": f"id::BIGINT AS id, gid, name, TRY_CAST(type AS INT) AS type, TRY_CAST(area AS BIGINT) AS area, TRY_CAST(begin_area AS BIGINT) AS begin_area, TRY_CAST(begin_date_year AS INT) AS begin_year, {TS}",
    "label": f"id::BIGINT AS id, gid, name, TRY_CAST(type AS INT) AS type, TRY_CAST(area AS BIGINT) AS area, {TS}",
    "release": f"id::BIGINT AS id, gid, artist_credit::BIGINT AS artist_credit, release_group::BIGINT AS release_group, TRY_CAST(status AS INT) AS status, {TS}",
    "release_label": f"release::BIGINT AS release, TRY_CAST(label AS BIGINT) AS label, {TS}",
    "release_country": "release::BIGINT AS release, TRY_CAST(date_year AS INT) AS y, TRY_CAST(date_month AS INT) AS m, TRY_CAST(date_day AS INT) AS d",
    "release_unknown_country": "release::BIGINT AS release, TRY_CAST(date_year AS INT) AS y, TRY_CAST(date_month AS INT) AS m, TRY_CAST(date_day AS INT) AS d",
    "artist_credit_name": "artist_credit::BIGINT AS artist_credit, position::INT AS position, artist::BIGINT AS artist",
    "l_artist_artist": f"id::BIGINT AS id, link::BIGINT AS link, entity0::BIGINT AS entity0, entity1::BIGINT AS entity1, {TS}",
    "l_artist_label": f"id::BIGINT AS id, link::BIGINT AS link, entity0::BIGINT AS entity0, entity1::BIGINT AS entity1, {TS}",
    "link": "id::BIGINT AS id, link_type::BIGINT AS link_type, TRY_CAST(begin_date_year AS INT) AS begin_y, TRY_CAST(begin_date_month AS INT) AS begin_m, "
            "TRY_CAST(end_date_year AS INT) AS end_y, TRY_CAST(created AS TIMESTAMPTZ) AS created",
    "link_type": "id::BIGINT AS id, entity_type0, entity_type1, name, link_phrase, reverse_link_phrase",
}
# --- extract only the needed members, stop early
need = {f"mbdump/{t}" for t in COLS}
with indexed_bzip2.open(ARCHIVE, parallelization=os.cpu_count()) as bz:
    tf = tarfile.open(fileobj=bz, mode="r|")
    for m in tf:
        if m.name in need:
            with tf.extractfile(m) as src, open(f"{RAW}/{m.name}", "wb") as dst:
                shutil.copyfileobj(src, dst, 16 << 20)
            need.discard(m.name)
            print(f"extracted {m.name} ({m.size/1e6:.0f} MB), {len(need)} left", flush=True)
            if not need:
                break
assert not need, f"missing tables: {need}"

con = duckdb.connect()
con.execute("SET enable_progress_bar=false; SET memory_limit='5GB'; SET threads=2")
TAB = chr(9)
for t, cols in COLS.items():
    cols = cols.split()
    path = f"{RAW}/mbdump/{t}"
    with open(path, encoding="utf-8", errors="replace") as f:
        n = f.readline().count(TAB) + 1
    assert n == len(cols), f"{t}: file has {n} columns, schema says {len(cols)}"
    spec = "{" + ", ".join(f"'{c}': 'VARCHAR'" for c in cols) + "}"
    con.execute(f"""COPY (SELECT {KEEP[t]} FROM read_csv('{path}', delim='{TAB}', header=false, quote='', escape='',
                    nullstr='\\N', columns={spec}, parallel=true)) TO '{OUT}/{t}.parquet' (FORMAT PARQUET, COMPRESSION ZSTD)""")
    rows = con.execute(f"SELECT count(*) FROM '{OUT}/{t}.parquet'").fetchone()[0]
    print(f"{t:26s} {rows:>12,} rows", flush=True)
