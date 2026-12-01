"""Read only the listened_at column of a parquet member inside the remote tar and report its time range."""
import os, sys, time, datetime as dt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pyarrow.compute as pc
import pyarrow.parquet as pq
from rangeio import RangeFile


def time_range(url, data_off, size):
    f = RangeFile(url, data_off, size, min_fetch=1 << 20)
    pf = pq.ParquetFile(f)
    col = pf.read(columns=["listened_at"]).column(0)
    mm = pc.min_max(col)
    return mm["min"].as_py(), mm["max"].as_py(), pf.metadata.num_rows, f.bytes_fetched


if __name__ == "__main__":
    url = sys.argv[1]
    for spec in sys.argv[2:]:
        hdr_off, size = (int(x) for x in spec.split(":"))
        t0 = time.time()
        lo, hi, n, fb = time_range(url, hdr_off + 512, size)
        print(f"hdr@{hdr_off}: rows={n:,} listened_at {lo} .. {hi}  (fetched {fb/1e6:.1f} MB, {time.time()-t0:.1f}s)", flush=True)
