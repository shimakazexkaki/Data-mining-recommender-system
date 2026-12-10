"""transe_train: TransE embeddings of the time-cut KG, and the scores they give every candidate (method side).

Reads only data/inputs/: kg/edges_artist and kg/edges_label (edges kept for the split: ok_strict_val for validation,
ok_strict for test), questions_<split>.jsonl (candidates) and user_history_2024 (liked artists). Never reads
data/answer_key/. No genres, area, year or type: they have no time stamps (README section 7, known issues 5 and 8).

Triples (one per fact)
  artist-artist  every relation is stored in both directions with two phrases (member of / has member) or one
                 (co-credited with, sibling of, married to). Each fact is kept once: rows with the other phrase are
                 turned around, and a one-phrase relation is kept as (smaller MBID, larger MBID). Relation = phrase
                 within rel_detail (21 kinds on validation).
  artist-label   (artist, phrase, label) for "released on" and every label relation (14 kinds).
  Every hub is kept: TransE has no hub threshold.
Model (Bordes et al. 2013)
  distance d(h, r, t) = || h + r - t ||_1; entity vectors have length 1 (set at the start and again after every step,
  only for the rows the step used); relation vectors normalised once at the start; init uniform(-6/sqrt(d), 6/sqrt(d)).
  loss: margin ranking, mean of max(0, margin + d(true triple) - d(corrupted triple)), 32 corrupted triples per true one.
  corruption: replace the head or the tail ("bern", Wang et al. 2014: the head with probability tph / (tph + hpt) of
  the relation) by a uniform random entity of the same kind (an artist by an artist, a label by a label).
  SparseAdam, learning rate 0.001, batch 4,096 true triples, 100 epochs, seed 2026.
Scores, every --eval-every epochs: each candidate against the user's liked artists (2024 plays >= 5, weight
log2(1 + plays), as KG-only) that have a vector:
  centroid  -|| c - u ||_1 with u the weighted mean of the liked artists' vectors
  knn10     -(mean of the 10 smallest || c - l ||_1; all of them if fewer than 10)
  wmean     -(weighted mean of || c - l ||_1)
  A candidate with no kept edge has no vector and gets -inf (last; ties by md5(candidate || qid) as kg_only_rank.py).
  A user with no liked artist in the KG gets -inf for every candidate.
Output: work/transe/<split>_d<dim>_m<margin>[_s<seed> if the seed is not 2026]/scores_ep<NNN>.npz with qids and, per scoring, a questions x 100 array
(candidates in file order), and meta.json (settings, sizes, coverage, loss per epoch, seconds). A run whose meta.json
says complete is skipped, so --grid can be started again after a stop.
GPU runs are not bit-for-bit repeatable: the sparse gradient sums use atomic adds.

usage (from the repository root):
  python scripts/transe_train.py --split val --grid            # the 4 settings of README 3.6 item 8 (dim x margin)
  python scripts/transe_train.py --split val --dim 128 --margin 1
  python scripts/transe_train.py --split val --grid --quick    # 2 epochs on 5% of the triples, 200 questions: only
                                                               # to check that it runs (writes work/transe_quick/)
  test (scripts/run_transe_test.sh): --split test with the final setting, --epochs E --eval-every E, --seed S
"""
import argparse
import json
import math
import os
import platform
import time

import duckdb
import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))).replace("\\", "/")
INP, KG = f"{ROOT}/data/inputs", f"{ROOT}/data/inputs/kg"
OK = {"val": "ok_strict_val", "test": "ok_strict"}
GRID = [(d, m) for d in (64, 128) for m in (1.0, 2.0)]
SCORINGS = ("centroid", "knn10", "wmean")
LIKED_MIN_PLAYS = 5
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.0f} s]", *a, flush=True)


def load_graph(split):
    """-> entity MBIDs (artists first, then labels), number of artists, relation names, triples (h, r, t) as int64,
    and whether each relation's tail is a label"""
    con = duckdb.connect()
    con.execute("SET enable_progress_bar=false; SET threads=4")
    ok = OK[split]
    con.execute(f"""CREATE TABLE ea AS SELECT DISTINCT src, dst, coalesce(rel_detail, rel) AS rd, phrase
                    FROM read_parquet('{KG}/edges_artist/*.parquet') WHERE {ok}""")
    # one direction per fact: the alphabetically first phrase of each rel_detail; one-phrase relations as (min, max)
    con.execute("""CREATE TABLE ph AS SELECT rd, min(phrase) AS p, count(DISTINCT phrase) AS n FROM ea GROUP BY 1""")
    bad = con.execute("SELECT rd, n FROM ph WHERE n > 2").fetchall()
    assert not bad, f"relations with more than two phrases: {bad}"
    con.execute("""CREATE TABLE aa AS SELECT DISTINCT
        CASE WHEN ph.n = 1 THEN least(src, dst) WHEN ea.phrase = ph.p THEN src ELSE dst END AS h,
        'artist: ' || ea.rd || ': ' || ph.p AS r,
        CASE WHEN ph.n = 1 THEN greatest(src, dst) WHEN ea.phrase = ph.p THEN dst ELSE src END AS t
        FROM ea JOIN ph USING (rd)""")
    con.execute(f"""CREATE TABLE al AS SELECT DISTINCT artist AS h, 'label: ' || coalesce(rel_detail, rel) || ': ' || phrase AS r,
                    label AS t FROM read_parquet('{KG}/edges_label/*.parquet') WHERE {ok}""")
    con.execute("""CREATE TABLE ent AS
        SELECT id, row_number() OVER (ORDER BY kind, id) - 1 AS i, kind FROM (
          SELECT DISTINCT id, 0 AS kind FROM (SELECT h AS id FROM aa UNION SELECT t FROM aa UNION SELECT h FROM al)
          UNION ALL SELECT DISTINCT t, 1 FROM al)""")
    n_art = con.execute("SELECT count(*) FROM ent WHERE kind = 0").fetchone()[0]
    assert con.execute("SELECT count(*) = count(DISTINCT id) FROM ent").fetchone()[0], "an MBID is both artist and label"
    con.execute("CREATE TABLE rels AS SELECT r, row_number() OVER (ORDER BY r) - 1 AS j FROM (SELECT DISTINCT r FROM aa UNION SELECT DISTINCT r FROM al)")
    tri = con.execute("""SELECT eh.i AS h, rl.j AS r, et.i AS t FROM (SELECT * FROM aa UNION ALL SELECT * FROM al) x
                         JOIN ent eh ON eh.id = x.h JOIN ent et ON et.id = x.t JOIN rels rl ON rl.r = x.r""").fetchnumpy()
    ids = con.execute("SELECT id FROM ent ORDER BY i").fetchnumpy()["id"].tolist()
    rel_names = [r for r, in con.execute("SELECT r FROM rels ORDER BY j").fetchall()]
    triples = np.stack([np.asarray(tri[c], dtype=np.int64) for c in ("h", "r", "t")], axis=1)
    tail_label = np.zeros(len(rel_names), bool)
    for j, r in enumerate(rel_names):
        tail_label[j] = r.startswith("label: ")
    return ids, n_art, rel_names, triples, tail_label


def bern_head_prob(triples, n_rel):
    """P(replace the head) per relation = tph / (tph + hpt) (Wang et al. 2014)"""
    p = np.zeros(n_rel)
    for j in range(n_rel):
        x = triples[triples[:, 1] == j]
        if len(x) == 0:
            p[j] = 0.5
            continue
        tph = len(x) / len(np.unique(x[:, 0]))
        hpt = len(x) / len(np.unique(x[:, 2]))
        p[j] = tph / (tph + hpt)
    return p


def load_questions(split, index, limit=None):
    """questions in file order -> qids, candidate entity indices (-1 = not in the KG), liked indices and weights"""
    with open(f"{INP}/questions_{split}.jsonl", encoding="utf-8") as f:
        qs = [json.loads(line) for line in f if line.strip()]
    if limit:
        qs = qs[:limit]
    con = duckdb.connect()
    con.execute("SET enable_progress_bar=false")
    con.execute("CREATE TABLE u (user_id BIGINT)")
    con.executemany("INSERT INTO u VALUES (?)", [(int(q["user_id"]),) for q in qs])
    liked = {}
    for uid, a, p in con.execute(f"""SELECT h.user_id, h.artist, h.plays_2024 FROM read_parquet('{INP}/user_history_2024/*.parquet') h
                                     WHERE h.plays_2024 >= {LIKED_MIN_PLAYS} AND h.user_id IN (SELECT user_id FROM u)
                                     ORDER BY h.user_id, h.artist""").fetchall():
        liked.setdefault(uid, []).append((a, p))
    qids, cands, lk, lw, n_liked = [], [], [], [], []
    for q in qs:
        assert len(q["candidates"]) == 100
        qids.append(q["qid"])
        cands.append([index.get(c, -1) for c in q["candidates"]])
        pairs = [(index[a], math.log2(1 + p)) for a, p in liked.get(int(q["user_id"]), []) if a in index]
        n_liked.append(len(liked.get(int(q["user_id"]), [])))
        lk.append(np.array([i for i, _ in pairs], dtype=np.int64))
        w = np.array([x for _, x in pairs], dtype=np.float32)
        lw.append(w / w.sum() if len(w) else w)
    return qids, np.array(cands, dtype=np.int64), lk, lw, np.array(n_liked)


@torch.no_grad()
def score_all(E, cands, lk, lw, dev):
    """questions x 100 scores per scoring; -inf where the candidate (or the whole user) has no vector"""
    Q = len(cands)
    out = {s: np.full((Q, 100), -np.inf, dtype=np.float32) for s in SCORINGS}
    for i in range(Q):
        if len(lk[i]) == 0:
            continue
        has = cands[i] >= 0
        if not has.any():
            continue
        C = E[torch.as_tensor(cands[i][has], device=dev)]
        L = E[torch.as_tensor(lk[i], device=dev)]
        w = torch.as_tensor(lw[i], device=dev)
        D = torch.cdist(C, L, p=1)                                      # candidates x liked
        u = (w[:, None] * L).sum(0)
        k = min(10, L.shape[0])
        res = {"centroid": -(C - u).abs().sum(1),
               "knn10": -D.topk(k, dim=1, largest=False).values.mean(1),
               "wmean": -(D * w[None, :]).sum(1)}
        for s in SCORINGS:
            out[s][i, has] = res[s].float().cpu().numpy()
    return out


def train_one(split, dim, margin, args, graph, questions, dev):
    ids, n_art, rel_names, triples, tail_label = graph
    qids, cands, lk, lw, n_liked = questions
    name = f"{split}_d{dim}_m{margin:g}" + ("" if args.seed == 2026 else f"_s{args.seed}")
    out = os.path.join(ROOT, "work", "transe_quick" if args.quick else "transe", name)
    os.makedirs(out, exist_ok=True)
    meta_path = os.path.join(out, "meta.json")
    if os.path.exists(meta_path) and json.load(open(meta_path, encoding="utf-8")).get("complete"):
        log(f"{name}: already complete, skipped")
        return
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    gen = torch.Generator(device=dev).manual_seed(args.seed)
    N, R = len(ids), len(rel_names)
    tri = triples
    if args.quick:
        tri = tri[np.random.default_rng(args.seed).random(len(tri)) < 0.05]
    H, Rr, T = (torch.as_tensor(tri[:, c], device=dev) for c in range(3))
    p_head = torch.as_tensor(bern_head_prob(tri, R), dtype=torch.float32, device=dev)
    t_label = torch.as_tensor(tail_label, device=dev)

    ent = torch.nn.Embedding(N, dim, sparse=True).to(dev)
    rel = torch.nn.Embedding(R, dim, sparse=True).to(dev)
    bound = 6 / math.sqrt(dim)
    with torch.no_grad():
        ent.weight.uniform_(-bound, bound, generator=gen)
        rel.weight.uniform_(-bound, bound, generator=gen)
        ent.weight.copy_(F.normalize(ent.weight, dim=1))
        rel.weight.copy_(F.normalize(rel.weight, dim=1))
    opt = torch.optim.SparseAdam(list(ent.parameters()) + list(rel.parameters()), lr=args.lr)
    M, B, K = len(tri), args.batch, args.negatives
    epochs = 2 if args.quick else args.epochs
    every = 1 if args.quick else args.eval_every
    meta = {"split": split, "dim": dim, "margin": margin, "lr": args.lr, "batch": B, "negatives": K, "epochs": epochs,
            "eval_every": every, "seed": args.seed, "quick": args.quick, "entities": N, "artists": n_art,
            "labels": N - n_art, "relations": rel_names, "triples": int(M),
            "triples_per_relation": np.bincount(tri[:, 1], minlength=R).tolist(),
            "questions": len(qids), "candidates_with_vector": float((cands >= 0).mean()),
            "liked_with_vector": float(sum(len(x) for x in lk) / max(1, n_liked.sum())),
            "users_without_liked_vector": int(sum(len(x) == 0 for x in lk)),
            "device": torch.cuda.get_device_name(dev) if dev.type == "cuda" else platform.processor() or "cpu",
            "torch": torch.__version__, "loss": [], "seconds": [], "checkpoints": [], "complete": False}
    log(f"{name}: {N:,} entities ({n_art:,} artists), {R} relations, {M:,} triples on {meta['device']}; "
        f"candidates with a vector {meta['candidates_with_vector']:.1%}")
    for ep in range(1, epochs + 1):
        t0, tot = time.time(), torch.zeros((), device=dev)
        perm = torch.randperm(M, device=dev, generator=gen)
        for b in range(0, M, B):
            idx = perm[b:b + B]
            h, r, t = H[idx], Rr[idx], T[idx]
            n = len(idx)
            head = torch.rand((n, K), device=dev, generator=gen) < p_head[r][:, None]
            rand_art = torch.randint(0, n_art, (n, K), device=dev, generator=gen)
            rand_tail = torch.where(t_label[r][:, None], torch.randint(n_art, N, (n, K), device=dev, generator=gen), rand_art)
            nh = torch.where(head, rand_art, h[:, None])
            nt = torch.where(head, t[:, None], rand_tail)
            rv = rel(r)
            pos = (ent(h) + rv - ent(t)).abs().sum(-1)
            neg = (ent(nh) + rv[:, None, :] - ent(nt)).abs().sum(-1)
            loss = F.relu(margin + pos[:, None] - neg).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            with torch.no_grad():
                used = torch.unique(torch.cat([h, t, nh.reshape(-1), nt.reshape(-1)]))
                ent.weight[used] = F.normalize(ent.weight[used], dim=1)
            tot += loss.detach() * n
        tot = float(tot)
        meta["loss"].append(round(tot / M, 6))
        meta["seconds"].append(round(time.time() - t0, 1))
        msg = f"{name} epoch {ep}: loss {tot / M:.4f}, {time.time() - t0:.0f} s"
        if ep % every == 0 or ep == epochs:
            S = score_all(ent.weight.detach(), cands, lk, lw, dev)
            np.savez_compressed(os.path.join(out, f"scores_ep{ep:03d}.npz"), qids=np.array(qids), **S)
            meta["checkpoints"].append(ep)
            msg += ", scores saved"
        log(msg)
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=1)
    meta["complete"] = True
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--grid", action="store_true", help="all 4 settings: dim {64, 128} x margin {1, 2}")
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--margin", type=float, default=1.0)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--lr", type=float, default=0.001)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--negatives", type=int, default=32)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--quick", action="store_true", help="2 epochs, 5%% of the triples, 200 questions: only to check that it runs")
    ap.add_argument("--cpu", action="store_true", help="use the CPU even if a GPU is available")
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    if dev.type == "cpu" and not args.quick:
        log("WARNING: no GPU; a full run on the CPU takes many hours")
    graph = load_graph(args.split)
    index = {m: i for i, m in enumerate(graph[0])}
    questions = load_questions(args.split, index, limit=200 if args.quick else None)
    log(f"graph and {len(questions[0]):,} questions loaded")
    for dim, margin in (GRID if args.grid else [(args.dim, args.margin)]):
        train_one(args.split, dim, margin, args, graph, questions, dev)
    log("done")


if __name__ == "__main__":
    main()
