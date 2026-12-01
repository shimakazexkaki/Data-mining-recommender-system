"""Probe windows at given GB offsets; for each parquet header found, print exact offset/size and listened_at range."""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from probe_tar import headers_in_window
from member_time_range import time_range
url, win = sys.argv[1], int(float(sys.argv[2]) * 1e6)
for gb in sys.argv[3:]:
    t0 = time.time()
    hs = [(o, ti) for o, ti in headers_in_window(url, int(float(gb) * 1e9), win) if ti.name.endswith(".parquet")]
    if not hs:
        print(f"@{gb}GB: no parquet header in window ({time.time()-t0:.0f}s)", flush=True); continue
    o, ti = hs[0]
    lo, hi, n, fb = time_range(url, o + 512, ti.size)
    print(f"@{gb}GB: {ti.name.split('/')[-1]} hdr_off={o} size={ti.size} rows={n:,} {lo} .. {hi} ({time.time()-t0:.0f}s)", flush=True)
