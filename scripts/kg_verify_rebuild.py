"""kg_verify_rebuild: check that a rebuilt KG (kg03) is the same as the previous one in every column the previous one had.

Use it after rebuilding the KG from the same MusicBrainz dump: every column that existed before must be identical
(row for row, as a multiset), and only the new columns may differ. The parquet files themselves can still look
different to git (more columns, other file boundaries), which is why the comparison is on the data.

usage:
  1. before kg03, keep a copy of the current KG:   copy data/inputs/kg to work/kg_before (and data/interim/kg_degree.parquet)
  2. run kg03
  3. python scripts/kg_verify_rebuild.py work/kg_before data/inputs/kg
"""
import sys

import duckdb

OLD, NEW = (a.replace("\\", "/") for a in sys.argv[1:3])
TABLES = {"edges_artist": "edges_artist/*.parquet", "edges_label": "edges_label/*.parquet", "labels": "labels.parquet",
          "nodes": "nodes/*.parquet", "artist_attributes": "artist_attributes.parquet"}
con = duckdb.connect()
con.execute("SET enable_progress_bar=false")
all_same = True
for name, files in TABLES.items():
    old_cols = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{OLD}/{files}')").fetchall()]
    new_cols = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{NEW}/{files}')").fetchall()]
    missing = [c for c in old_cols if c not in new_cols]
    if missing:
        print(f"{name}: columns missing in the new KG: {missing}")
        all_same = False
        continue
    cols = ", ".join(old_cols)
    old = f"(SELECT {cols} FROM read_parquet('{OLD}/{files}'))"
    new = f"(SELECT {cols} FROM read_parquet('{NEW}/{files}'))"
    n_old = con.execute(f"SELECT count(*) FROM {old}").fetchone()[0]
    n_new = con.execute(f"SELECT count(*) FROM {new}").fetchone()[0]
    only_old = con.execute(f"SELECT count(*) FROM ({old} EXCEPT ALL {new})").fetchone()[0]
    only_new = con.execute(f"SELECT count(*) FROM ({new} EXCEPT ALL {old})").fetchone()[0]
    same = only_old == 0 and only_new == 0
    all_same &= same
    print(f"{name:18s} rows old {n_old:>9,} new {n_new:>9,} | only in old {only_old} | only in new {only_new} | "
          f"{'IDENTICAL' if same else 'DIFFERENT'} | added columns {[c for c in new_cols if c not in old_cols]}")
print("OK: every previous column is identical" if all_same else "PROBLEM: the rebuilt KG differs from the previous one")
sys.exit(0 if all_same else 1)
