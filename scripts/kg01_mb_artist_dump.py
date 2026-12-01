"""Stream the MusicBrainz artist JSON dump (tar.xz) once and keep a compact KG view of every artist.

Outputs (parquet):
  artists.parquet      id, name, type, area_id, area_name, begin_area_id, begin_year, n_genres, genres, n_tags, n_rels, n_url_rels
  artist_edges.parquet src, dst, type, direction, begin, end          (artist-artist relations)
  label_edges.parquet  src, label, type, begin, end                   (artist-label relations, e.g. recording contract)
"""
import sys, tarfile, time
import orjson, requests
import pyarrow as pa, pyarrow.parquet as pq

URL, OUT = sys.argv[1], sys.argv[2]
A, E, L = [], [], []
wa = we = wl = None
t0, n = time.time(), 0


def flush(final=False):
    global wa, we, wl, A, E, L
    if A:
        t = pa.Table.from_pylist(A)
        wa = wa or pq.ParquetWriter(f"{OUT}/artists.parquet", t.schema)
        wa.write_table(t.cast(wa.schema)); A = []
    if E:
        t = pa.Table.from_pylist(E)
        we = we or pq.ParquetWriter(f"{OUT}/artist_edges.parquet", t.schema)
        we.write_table(t.cast(we.schema)); E = []
    if L:
        t = pa.Table.from_pylist(L)
        wl = wl or pq.ParquetWriter(f"{OUT}/label_edges.parquet", t.schema)
        wl.write_table(t.cast(wl.schema)); L = []
    if final:
        for w in (wa, we, wl):
            if w: w.close()


def s(x):
    return x if isinstance(x, str) else None


with requests.get(URL, stream=True, timeout=120, headers={"User-Agent": "nycu-hw3-feasibility/0.1"}) as r:
    r.raise_for_status()
    tf = tarfile.open(fileobj=r.raw, mode="r|xz")
    for m in tf:
        if m.name != "mbdump/artist":
            continue
        for line in tf.extractfile(m):
            d = orjson.loads(line)
            rels = d.get("relations") or []
            area, barea, ls = d.get("area") or {}, d.get("begin-area") or {}, d.get("life-span") or {}
            genres = sorted(d.get("genres") or [], key=lambda g: -g.get("count", 0))
            by = (ls.get("begin") or "")[:4]
            A.append(dict(id=d["id"], name=d.get("name"), type=s(d.get("type")),
                          area_id=s(area.get("id")), area_name=s(area.get("name")),
                          begin_area_id=s(barea.get("id")), begin_year=int(by) if by.isdigit() else None,
                          n_genres=len(genres), genres="|".join(g["name"] for g in genres[:5]),
                          n_tags=len(d.get("tags") or []), n_rels=len(rels),
                          n_url_rels=sum(1 for x in rels if x.get("target-type") == "url")))
            for x in rels:
                tt = x.get("target-type")
                if tt == "artist" and x.get("artist"):
                    E.append(dict(src=d["id"], dst=x["artist"]["id"], type=x.get("type"), direction=x.get("direction"),
                                  begin=s(x.get("begin")), end=s(x.get("end"))))
                elif tt == "label" and x.get("label"):
                    L.append(dict(src=d["id"], label=x["label"]["id"], type=x.get("type"),
                                  begin=s(x.get("begin")), end=s(x.get("end"))))
            n += 1
            if n % 200000 == 0:
                flush()
                print(f"{n:,} artists, {time.time()-t0:.0f}s", flush=True)
        break
flush(final=True)
print(f"done: {n:,} artists in {time.time()-t0:.0f}s", flush=True)
