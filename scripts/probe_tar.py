"""Find tar headers inside an arbitrary byte window of a remote uncompressed tar, then read parquet footers.

Library + CLI.  CLI: probe_tar.py URL offset_GB [window_MB]
"""
import os, sys, tarfile, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pyarrow.parquet as pq
from rangeio import fetch, RangeFile


def valid_header(blk):
    if len(blk) < 512 or blk[257:262] != b"ustar":
        return False
    try:
        chk = int(blk[148:156].split(b"\0")[0].strip() or b"0", 8)
    except ValueError:
        return False
    s = sum(blk[:148]) + 8 * 32 + sum(blk[156:512])
    return chk == s


def headers_in_window(url, off, length):
    """Return list of (header_offset, TarInfo) for valid ustar headers in [off, off+length)."""
    off -= off % 512
    buf = fetch(url, off, off + length)
    out = []
    for i in range(0, len(buf) - 511, 512):
        blk = buf[i:i + 512]
        if valid_header(blk):
            ti = tarfile.TarInfo.frombuf(blk, "utf-8", "surrogateescape")
            out.append((off + i, ti))
    return out


def parquet_info(url, data_off, size):
    f = RangeFile(url, data_off, size, min_fetch=128 * 1024)
    md = pq.ParquetFile(f).metadata
    names = [md.schema.column(i).path for i in range(md.num_columns)]
    ts = names.index("listened_at")
    tmin = tmax = None
    colbytes = {n: 0 for n in names}
    for rg in range(md.num_row_groups):
        g = md.row_group(rg)
        for i, n in enumerate(names):
            colbytes[n] += g.column(i).total_compressed_size
        st = g.column(ts).statistics
        if st is not None and st.has_min_max:
            lo, hi = st.min, st.max
            lo = lo.timestamp() if hasattr(lo, "timestamp") else lo
            hi = hi.timestamp() if hasattr(hi, "timestamp") else hi
            tmin = lo if tmin is None else min(tmin, lo)
            tmax = hi if tmax is None else max(tmax, hi)
    return dict(rows=md.num_rows, row_groups=md.num_row_groups, tmin=tmin, tmax=tmax, colbytes=colbytes)


if __name__ == "__main__":
    import datetime as dt
    url, gb = sys.argv[1], float(sys.argv[2])
    win = int(float(sys.argv[3]) * 1e6) if len(sys.argv) > 3 else 64 * 10**6
    t0 = time.time()
    hs = headers_in_window(url, int(gb * 1e9), win)
    print(f"window @ {gb} GB, {win/1e6:.0f} MB: {len(hs)} headers ({time.time()-t0:.1f}s)")
    for ho, ti in hs[:5]:
        line = f"  hdr@{ho/1e9:.4f}GB {ti.name} size={ti.size/1e6:.1f}MB"
        if ti.name.endswith(".parquet"):
            info = parquet_info(url, ho + 512, ti.size)
            f = lambda x: dt.datetime.utcfromtimestamp(x).strftime("%Y-%m-%d") if x else None
            line += f" rows={info['rows']:,} {f(info['tmin'])}..{f(info['tmax'])} rg={info['row_groups']}"
        print(line, flush=True)
