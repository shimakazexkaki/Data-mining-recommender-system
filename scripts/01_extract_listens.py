"""Walk the remote ListenBrainz spark-dump tar from a known header and extract per-(user, artist credit, period) counts.

Only 4 of 11 columns are fetched (user_id, listened_at, artist_credit_id, artist_credit_mbids) via HTTP Range.
Periods (UTC, by listened_at):
  0 = P  lookback  [start of first member .. 2024-01-01)   only used to check "never heard before"
  1 = H  history   [2024-01-01 .. 2025-01-01)
  2 = V  valid     [2025-01-01 .. 2025-07-01)
  3 = T  test      [2025-07-01 .. 2026-01-01)
usage: python 01_extract_listens.py URL start_hdr_off out_dir [workers]
"""
import json, os, queue, sys, tarfile, threading, time
from datetime import datetime, timezone
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pyarrow as pa, pyarrow.compute as pc, pyarrow.parquet as pq
from rangeio import fetch, RangeFile

URL, START, OUT = sys.argv[1], int(sys.argv[2]), sys.argv[3]
WORKERS = int(sys.argv[4]) if len(sys.argv) > 4 else 4
os.makedirs(f"{OUT}/agg", exist_ok=True)
ts = lambda y, m, d: int(datetime(y, m, d, tzinfo=timezone.utc).timestamp())
B_H, B_V, B_T, B_END = ts(2024, 1, 1), ts(2025, 1, 1), ts(2025, 7, 1), ts(2026, 1, 1)

stop = threading.Event()
q = queue.Queue(maxsize=16)
log_lock = threading.Lock()
mlog = open(f"{OUT}/members.jsonl", "a")


def parse_pax(data):
    recs, i = {}, 0
    while i < len(data):
        sp = data.index(b" ", i)
        ln = int(data[i:sp])
        k, v = data[sp + 1:i + ln - 1].split(b"=", 1)
        recs[k.decode()] = v.decode("utf-8", "surrogateescape")
        i += ln
    return recs


def walker():
    off = START
    while not stop.is_set():
        buf = fetch(URL, off, off + 4096)
        pax = {}
        p = 0
        while True:  # consume pax / longname headers until a regular member header
            blk = buf[p:p + 512]
            if blk == b"\0" * 512:
                q.put(None); return
            ti = tarfile.TarInfo.frombuf(blk, "utf-8", "surrogateescape")
            if ti.type in (tarfile.XHDTYPE, tarfile.XGLTYPE):
                dlen = ((ti.size + 511) // 512) * 512
                if p + 512 + dlen + 512 > len(buf):
                    buf += fetch(URL, off + len(buf), off + p + 512 + dlen + 1024)
                pax = parse_pax(buf[p + 512:p + 512 + ti.size])
                p += 512 + dlen
                continue
            break
        name = pax.get("path", ti.name)
        size = int(pax.get("size", ti.size))
        data_off = off + p + 512
        if name.endswith(".parquet"):
            q.put((name.split("/")[-1], off, data_off, size))
        off = data_off + ((size + 511) // 512) * 512
    q.put(None)


def process(name, hdr_off, data_off, size):
    out_part = f"{OUT}/agg/{name}"
    if os.path.exists(out_part + ".done"):
        return
    f = RangeFile(URL, data_off, size, min_fetch=1 << 20)
    pf = pq.ParquetFile(f)
    md = pf.metadata
    rows = md.num_rows
    # prefetch exactly the column chunks we need, in parallel, one request per (coalesced) chunk
    need = {"listened_at", "user_id", "artist_credit_id", "artist_credit_mbids.list.element"}
    ranges = []
    for rg in range(md.num_row_groups):
        g = md.row_group(rg)
        for i in range(md.num_columns):
            c = g.column(i)
            if c.path_in_schema in need:
                start = c.dictionary_page_offset if c.has_dictionary_page and c.dictionary_page_offset else c.data_page_offset
                ranges.append((start, start + c.total_compressed_size))
    f.prefetch(ranges)
    t = pc.divide(pc.cast(pf.read(columns=["listened_at"]).column(0), pa.int64()), 10**9)
    mm = pc.min_max(t)
    tmin, tmax = mm["min"].as_py(), mm["max"].as_py()
    rec = dict(name=name, hdr_off=hdr_off, size=size, rows=rows, tmin=tmin, tmax=tmax)
    if tmin >= B_END:
        stop.set()
    if tmax < START_TS or tmin >= B_END:
        rec.update(in_range=0)
    else:
        tbl = pf.read(columns=["user_id", "listened_at", "artist_credit_id", "artist_credit_mbids"])
        sec = pc.divide(pc.cast(tbl["listened_at"], pa.int64()), 10**9)
        keep = pc.less(sec, B_END)
        tbl, sec = tbl.filter(keep), sec.filter(keep)
        period = pc.if_else(pc.less(sec, B_H), 0, pc.if_else(pc.less(sec, B_V), 1, pc.if_else(pc.less(sec, B_T), 2, 3)))
        tbl = tbl.append_column("period", pc.cast(period, pa.int8()))
        agg = tbl.group_by(["user_id", "artist_credit_id", "period"], use_threads=False).aggregate([("listened_at", "count")])
        agg = agg.rename_columns(["user_id", "artist_credit_id", "period", "n"])
        pq.write_table(agg, out_part + ".agg.parquet")
        mapped = tbl.filter(pc.is_valid(tbl["artist_credit_id"]))
        cred = pa.table({"artist_credit_id": mapped["artist_credit_id"],
                         "mbids": pc.binary_join(mapped["artist_credit_mbids"], ",")})
        cred = cred.group_by("artist_credit_id", use_threads=False).aggregate([("mbids", "min")])
        pq.write_table(cred, out_part + ".credits.parquet")
        rec.update(in_range=tbl.num_rows, mapped=mapped.num_rows,
                   by_period=[int(x) for x in pc.value_counts(period).field(1).to_pylist()],
                   periods=[int(x) for x in pc.value_counts(period).field(0).to_pylist()])
    rec["fetched_mb"] = round(f.bytes_fetched / 1e6, 1)
    with log_lock:
        mlog.write(json.dumps(rec) + "\n"); mlog.flush()
    open(out_part + ".done", "w").close()


def worker():
    while True:
        item = q.get()
        if item is None:
            q.put(None); return
        for attempt in range(4):
            try:
                process(*item); break
            except Exception as e:
                print(f"error {item[0]} attempt {attempt}: {e!r}", flush=True)
                time.sleep(5)


START_TS = 0  # set from first member's tmin (lookback starts wherever the walk starts)
t0 = time.time()
threads = [threading.Thread(target=walker, daemon=True)] + [threading.Thread(target=worker, daemon=True) for _ in range(WORKERS)]
for th in threads:
    th.start()
last = 0
while any(th.is_alive() for th in threads[1:]):
    time.sleep(30)
    n = sum(1 for _ in open(f"{OUT}/members.jsonl"))
    print(f"[{time.time()-t0:5.0f}s] members done: {n} (+{n-last}), queue={q.qsize()}, stop={stop.is_set()}", flush=True)
    last = n
print("finished", time.time() - t0)
