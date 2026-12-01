"""HTTP Range helpers: read members of a huge uncompressed tar on a web server without downloading it."""
import io, threading, time
import requests

UA = "nycu-hw3-feasibility/0.1 (course project feasibility check)"
_local = threading.local()
_pool, _pool_lock = None, threading.Lock()


def _shared_pool(n=12):
    global _pool
    with _pool_lock:
        if _pool is None:
            from concurrent.futures import ThreadPoolExecutor
            _pool = ThreadPoolExecutor(n)
        return _pool


def session():
    s = getattr(_local, "s", None)
    if s is None:
        s = requests.Session()
        s.headers["User-Agent"] = UA
        _local.s = s
    return s


def fetch(url, start, end, retries=5):
    """Return bytes [start, end) of url."""
    for attempt in range(retries):
        try:
            r = session().get(url, headers={"Range": f"bytes={start}-{end - 1}"}, timeout=120)
            if r.status_code == 206:
                if len(r.content) != end - start:
                    raise IOError(f"short read {len(r.content)} != {end - start}")
                return r.content
            raise IOError(f"HTTP {r.status_code}")
        except Exception as e:  # network hiccup through the proxy: back off and retry
            if attempt == retries - 1:
                raise
            time.sleep(2 * (attempt + 1))


class RangeFile(io.RawIOBase):
    """Seekable read-only file view of bytes [base, base+size) of a remote URL.

    Keeps a small cache of the last fetched block so pyarrow's many tiny reads
    (footer length, footer, page headers) don't each become a request.
    """

    def __init__(self, url, base, size, min_fetch=256 * 1024):
        self.url, self.base, self.size = url, base, size
        self.pos = 0
        self.min_fetch = min_fetch
        self.cache_start, self.cache = 0, b""
        self.bytes_fetched = 0
        self.segments = []  # prefetched (start, bytes) pieces, relative to base

    def prefetch(self, ranges, gap=2 << 20):
        """Fetch many [start, end) ranges (relative to base) in parallel, coalescing ones closer than `gap`.

        Uses one shared, persistent thread pool so HTTP connections are reused instead of piling up.
        """
        ex = _shared_pool()
        merged = []
        for s, e in sorted(ranges):
            if merged and s - merged[-1][1] <= gap:
                merged[-1][1] = max(merged[-1][1], e)
            else:
                merged.append([s, e])
        datas = list(ex.map(lambda r: fetch(self.url, self.base + r[0], self.base + r[1]), merged))
        for (s, e), d in zip(merged, datas):
            self.segments.append((s, d))
            self.bytes_fetched += e - s

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        if whence == 0:
            self.pos = off
        elif whence == 1:
            self.pos += off
        else:
            self.pos = self.size + off
        return self.pos

    def readinto(self, b):
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        s, e = self.pos, self.pos + n
        for ss, d in self.segments:
            if s >= ss and e <= ss + len(d):
                b[:n] = d[s - ss: s - ss + n]
                self.pos += n
                return n
        cs, ce = self.cache_start, self.cache_start + len(self.cache)
        if not (s >= cs and e <= ce):
            fe = min(self.size, max(e, s + self.min_fetch))
            self.cache = fetch(self.url, self.base + s, self.base + fe)
            self.cache_start = s
            self.bytes_fetched += fe - s
            cs = s
        b[:n] = self.cache[s - cs: s - cs + n]
        self.pos += n
        return n
