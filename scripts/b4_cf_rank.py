"""b4_cf_rank: B4 collaborative filtering. No LLM, no KG: only who listened to what in 2024.

Input: data/inputs/user_history_2024/ (the 5,000 sampled users' 2024 plays as primary artist) and the questions.
Never reads data/answer_key/ or data/analysis/.

The listening matrix X has one row per user and one column per artist with at least 2 listeners in 2024 (an artist
only one person played cannot link two people). Every candidate has 3-22 listeners, so every candidate is a column.
Cell value: 1 (--weight binary) or 1 + ln(plays) (--weight log).

Every candidate c of the question for user u is scored as   score(c) = sum over listeners v of c of  X[v, c] * g(u, v)
where g(u, v) says how much v's taste counts for u:

  itemknn   g(u, v) = sum over artists a of  X[u, a] * X[v, a] / |a|^alpha   /   |v|^beta
            = item-item co-listening: c gets credit from every artist u plays that c's listeners also play.
              |a| = norm of artist a's column (alpha down-weights very common artists),
              |v| = norm of user v's row   (beta down-weights users who play thousands of artists).
  userknn   g(u, v) = cosine(u, v) if v is one of u's k most similar users, else 0.

The user's own row never counts (u has never played any candidate). Candidates with score 0 are ordered by
md5(candidate || qid), as in kg_only_rank.py. Within a question every candidate has the same number of 2024
listeners, so the score cannot win by popularity alone.

The default settings are the ones chosen on validation by b4_tune_on_validation.py (see reports/b4_tuning_val.md).

usage:
  python scripts/b4_cf_rank.py --split val                    -> outputs/predictions/b4_val.jsonl
  python scripts/b4_cf_rank.py --split test
  python scripts/b4_cf_rank.py --split val --algo userknn --k 100 --name b4_userknn
  python scripts/b4_cf_rank.py --split val --limit 1000 --name b4_1000   (same subset as llm_rank.py --limit 1000)
"""
import argparse
import hashlib
import json
import os
import sys
import time

import duckdb
import numpy as np
import scipy.sparse as sp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rank_data as rd  # noqa: E402

# chosen on validation by b4_tune_on_validation.py
DEFAULTS = dict(algo="itemknn", weight="binary", alpha=1.5, beta=2.0, k=200)


def load_matrix(root, weight):
    """-> X (csr, users x artists, float32), user_ids (np.int64 array), artists (list of MBIDs)"""
    con = duckdb.connect()
    con.execute("SET enable_progress_bar=false")
    con.execute(f"CREATE TEMP TABLE h AS SELECT user_id, artist, plays_2024 AS p "
                f"FROM read_parquet('{root}/data/inputs/user_history_2024/*.parquet') WHERE plays_2024 >= 1")
    con.execute("CREATE TEMP TABLE a AS SELECT artist, (row_number() OVER (ORDER BY artist)) - 1 AS ai "
                "FROM h GROUP BY artist HAVING count(*) >= 2")
    con.execute(f"CREATE TEMP TABLE u AS SELECT user_id, (row_number() OVER (ORDER BY user_id)) - 1 AS ui "
                f"FROM read_parquet('{root}/data/inputs/users.parquet')")
    d = con.execute("SELECT u.ui, a.ai, h.p FROM h JOIN a USING (artist) JOIN u USING (user_id)").fetchnumpy()
    users = con.execute("SELECT user_id FROM u ORDER BY ui").fetchnumpy()["user_id"]
    artists = [r[0] for r in con.execute("SELECT artist FROM a ORDER BY ai").fetchall()]
    p = d["p"].astype(np.float64)
    val = np.ones_like(p) if weight == "binary" else 1.0 + np.log(p)
    X = sp.csr_matrix((val.astype(np.float32), (d["ui"].astype(np.int64), d["ai"].astype(np.int64))),
                      shape=(len(users), len(artists)))
    return X, users, artists


def col_norms(X):
    return np.sqrt(np.asarray(X.multiply(X).sum(axis=0)).ravel()) + 1e-12


def row_norms(X):
    return np.sqrt(np.asarray(X.multiply(X).sum(axis=1)).ravel()) + 1e-12


def gram(X, alpha):
    """M[u, v] = sum_a X[u, a] X[v, a] / |a|^alpha   (dense users x users, float32)"""
    Xa = X @ sp.diags((col_norms(X) ** -alpha).astype(np.float32)) if alpha else X
    M = (Xa @ X.T).toarray().astype(np.float32)
    np.fill_diagonal(M, 0.0)
    return M


def g_itemknn(M, X, beta):
    return M * (row_norms(X) ** -beta).astype(np.float32)[None, :] if beta else M


def g_userknn(M0, X, k):
    """M0 = gram(X, 0). Cosine of users, keep each user's k most similar users."""
    n = row_norms(X).astype(np.float32)
    C = M0 / n[:, None] / n[None, :]
    if k and k < C.shape[1] - 1:
        thr = -np.partition(-C, k - 1, axis=1)[:, k - 1]  # k-th largest per row
        C = np.where(C >= thr[:, None], C, 0.0).astype(np.float32)
    return C


class Scorer:
    """Scores the candidates of many questions from one g(u, v) matrix."""

    def __init__(self, X, users, artists):
        self.Xc = X.tocsc()
        self.uidx = {int(u): i for i, u in enumerate(users)}
        self.aidx = {a: j for j, a in enumerate(artists)}

    def rank(self, G, q, k=10):
        u = self.uidx[int(q["user_id"])]
        g = G[u]
        ip, ind, dat = self.Xc.indptr, self.Xc.indices, self.Xc.data
        scores = {}
        for c in q["candidates"]:
            j = self.aidx.get(c)
            if j is None:
                scores[c] = 0.0
                continue
            s, e = ip[j], ip[j + 1]
            scores[c] = float(g[ind[s:e]] @ dat[s:e])
        order = sorted(q["candidates"], key=lambda c: (-round(scores[c], 9),
                                                       hashlib.md5((c + q["qid"]).encode()).hexdigest()))
        return order[:k], scores


def build_g(X, algo, alpha, beta, k):
    if algo == "itemknn":
        return g_itemknn(gram(X, alpha), X, beta)
    return g_userknn(gram(X, 0.0), X, k)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=".")
    ap.add_argument("--split", required=True, choices=["val", "test"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--name", default="b4")
    ap.add_argument("--algo", default=DEFAULTS["algo"], choices=["itemknn", "userknn"])
    ap.add_argument("--weight", default=DEFAULTS["weight"], choices=["binary", "log"])
    ap.add_argument("--alpha", type=float, default=DEFAULTS["alpha"], help="itemknn: down-weight common artists")
    ap.add_argument("--beta", type=float, default=DEFAULTS["beta"], help="itemknn: down-weight users with many artists")
    ap.add_argument("--k", type=int, default=DEFAULTS["k"], help="userknn: number of similar users (0 = all)")
    args = ap.parse_args()
    R, t0 = args.root, time.time()

    qs = rd.select_questions(rd.load_questions(R, args.split), args.limit)
    X, users, artists = load_matrix(R, args.weight)
    print(f"matrix: {X.shape[0]:,} users x {X.shape[1]:,} artists, {X.nnz:,} cells ({time.time() - t0:.0f} s)", flush=True)
    G = build_g(X, args.algo, args.alpha, args.beta, args.k)
    sc = Scorer(X, users, artists)

    os.makedirs(f"{R}/outputs/predictions", exist_ok=True)
    out = f"{R}/outputs/predictions/{args.name}_{args.split}.jsonl"
    n_zero = 0
    with open(out, "w", encoding="utf-8") as f:
        for q in sorted(qs, key=lambda x: x["qid"]):
            ranking, scores = sc.rank(G, q)
            n_zero += sum(scores[c] == 0 for c in q["candidates"])
            f.write(json.dumps({"qid": q["qid"], "ranking": ranking}) + "\n")
    settings = {k: getattr(args, k) for k in ("algo", "weight", "alpha", "beta", "k")}
    print(f"{len(qs)} questions -> {out} | settings {settings} | "
          f"{n_zero / (100 * len(qs)):.1%} of candidates score 0 | {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
