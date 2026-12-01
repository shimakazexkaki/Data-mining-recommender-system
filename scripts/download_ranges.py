"""Download a big file in 64 MB HTTP Range chunks with a few parallel connections and per-chunk retries.

Why: the network path can reset long single connections, which kills a plain `curl | bzip2 -dc` stream.
Chunks that fail are simply fetched again; finished chunks are never re-downloaded (resumable).
usage: python download_ranges.py <url> <out_file> [workers]
"""
import os, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests

URL, OUT = sys.argv[1], sys.argv[2]
WORKERS = int(sys.argv[3]) if len(sys.argv) > 3 else 4
CHUNK = 64 << 20
UA = {"User-Agent": "nycu-hw3/0.1 (course project)"}
size = int(requests.head(URL, headers=UA, timeout=60, allow_redirects=True).headers["content-length"])
done_dir = OUT + ".parts"
os.makedirs(done_dir, exist_ok=True)
if not os.path.exists(OUT) or os.path.getsize(OUT) != size:
    with open(OUT, "wb") as f:
        f.truncate(size)
chunks = [(i, s, min(size, s + CHUNK)) for i, s in enumerate(range(0, size, CHUNK))]
todo = [c for c in chunks if not os.path.exists(f"{done_dir}/{c[0]}")]
print(f"{size/1e9:.2f} GB, {len(chunks)} chunks, {len(todo)} to fetch", flush=True)


def get(c):
    i, s, e = c
    for attempt in range(8):
        try:
            r = requests.get(URL, headers={**UA, "Range": f"bytes={s}-{e - 1}"}, timeout=120)
            if r.status_code != 206 or len(r.content) != e - s:
                raise IOError(f"status {r.status_code}, {len(r.content)} bytes")
            with open(OUT, "r+b") as f:
                f.seek(s)
                f.write(r.content)
            open(f"{done_dir}/{i}", "w").close()
            return i
        except Exception as ex:
            time.sleep(3 * (attempt + 1))
            last = ex
    raise IOError(f"chunk {i} failed: {last!r}")


t0, n = time.time(), 0
with ThreadPoolExecutor(WORKERS) as ex:
    for fut in as_completed([ex.submit(get, c) for c in todo]):
        fut.result()
        n += 1
        if n % 10 == 0 or n == len(todo):
            print(f"  {n}/{len(todo)} chunks, {n*CHUNK/1e6/(time.time()-t0):.1f} MB/s", flush=True)
print("complete" if len(os.listdir(done_dir)) == len(chunks) else "INCOMPLETE", flush=True)
