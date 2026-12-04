"""explain_question: how KG-only, KG match and B4 arrive at their scores on one validation question, with the numbers behind
them. The worked example in docs/專案說明.md is the output for val-00533.

KG-only and B4 scores are recomputed from data/inputs/ and compared with the stored paths and with b4_cf_rank.py; the
script stops if they differ. It reads answers_val.jsonl to mark the answer, so it is for analysis only. Validation only.

usage (about half a minute):
  python scripts/explain_question.py val-00533 "The Arcane Order" "Cyco Miko" "Paul Personne"
  The answer is always shown. The names are other candidates of that question to compare it with; without names these are
  the first choices of the three methods.
"""
import argparse
import glob
import hashlib
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b4_cf_rank as b4  # noqa: E402
import kg_match as km  # noqa: E402
import rank_data as rd  # noqa: E402

WEIGHT = dict(km.RELATION_WEIGHT, released_on=0.6, label_relation=0.6)     # as kg04


def ranks(q, score):
    """candidate -> rank by score, ties by md5(candidate || qid) as in kg_only_rank.py"""
    order = sorted(q["candidates"], key=lambda c: (-score[c], hashlib.md5((c + q["qid"]).encode()).hexdigest()))
    return {c: r for r, c in enumerate(order, 1)}


def path_lines(con, R, q, c):
    """the stored paths of a candidate, each with the formula of its score"""
    rows = con.execute(f"""
        SELECT p.rel1, p.rel2, p.score, p.path_text, h.plays_2024, coalesce(l.n_artists_strict_val, d.n)
        FROM read_parquet('{R}/data/inputs/kg_paths_val.parquet') p
        JOIN read_parquet('{R}/data/inputs/user_history_2024/*.parquet') h ON h.user_id = {q['user_id']} AND h.artist = p.start_artist
        LEFT JOIN read_parquet('{R}/data/inputs/kg/labels.parquet') l ON l.label = p.mid
        LEFT JOIN (SELECT src, count(DISTINCT dst) AS n FROM read_parquet('{R}/data/inputs/kg/edges_artist/*.parquet')
                   WHERE ok_strict_val GROUP BY 1) d ON d.src = p.mid
        WHERE p.qid = '{q['qid']}' AND p.candidate = '{c}' ORDER BY p.path_rank""").fetchall()
    for r1, r2, stored, text, plays, size in rows:
        s = (2 * WEIGHT[r1] if r2 is None else WEIGHT[r1] * WEIGHT[r2] / math.log2(2 + size)) * math.log2(1 + plays)
        if abs(s - stored) > 1e-3:
            sys.exit(f"path score {s:.4f} differs from the stored {stored}: {text}")
        how = f"2 x {WEIGHT[r1]}" if r2 is None else f"{WEIGHT[r1]} x {WEIGHT[r2]} / log2(2 + {size})"
        yield f"{stored:.4f} = {how} x log2(1 + {plays})   {text}"


def fact_lines(kg, ls, i):
    """the candidate's own genres, area and decade: the listener's share, the share among cold artists, ln of the ratio"""
    for kind in ("genre", "area", "era"):
        F, values = kg.facts[kind]
        known = (np.diff(F.indptr) > 0).astype(float)
        total = float((ls.weight @ known)[0])
        for v in km.row(F, i)[0]:
            base = (F[kg.cold][:, v].sum() + 1) / (known[kg.cold].sum() + 1)
            L = ls.log_lift[kind][0][v]
            yield (f"{values[v]}: {ls.share[kind][0][v] * total:.1f} of the listener's {total:.1f} ({ls.share[kind][0][v]:.1%}), "
                   f"{base:.2%} of the cold artists -> x{math.exp(L):.2f}, ln {L:.3f}")


def b4_lines(X, G, u, j, score):
    """the 2024 listeners of a candidate and what each of them adds to its B4 score"""
    Xc, cn, rn, d = X.tocsc(), b4.col_norms(X), b4.row_norms(X), b4.DEFAULTS
    total = 0.0
    for v in sorted(Xc.indices[Xc.indptr[j]:Xc.indptr[j + 1]], key=lambda v: -G[u, v]):
        shared = np.intersect1d(X[u].indices, X[v].indices)
        a, n = (cn[shared] ** -d["alpha"]).sum(), rn[v] ** d["beta"]
        total += a / n
        yield f"{a / n:.5f} = {a:.3f} / {n:.0f}   plays {n:.0f} artists, {len(shared)} of them shared with this listener"
    if abs(total - score) > 1e-5:
        sys.exit(f"B4 score {total:.6f} differs from b4_cf_rank.py's {score:.6f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("qid", help="a validation question, e.g. val-00533")
    ap.add_argument("names", nargs="*", help="candidates to compare with the answer")
    ap.add_argument("--root", default=".")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    R = args.root
    q = next((x for x in rd.load_questions(R, "val") if x["qid"] == args.qid), None)
    if q is None:
        ap.error(f"{args.qid} is not a validation question")
    with open(f"{R}/data/answer_key/answers_val.jsonl", encoding="utf-8") as f:
        answer = next(r["positive"] for r in map(json.loads, f) if r["qid"] == args.qid)

    con = rd._con()
    paths = rd.load_path_scores(R, "val", [q["qid"]])
    kg_only = {c: paths.get((q["qid"], c), 0.0) for c in q["candidates"]}
    kg = km.KG(R, "val")
    ls = km.Listeners(R, kg, [q])
    F = km.features(kg, ls)
    s = km.score(R, "val", [q], F)[0]
    match = dict(zip(q["candidates"], s))
    chance = dict(zip(q["candidates"], km.chances(s, km.load_meta(R)["temperature"])))
    d = b4.DEFAULTS
    X, users, artists = b4.load_matrix(R, d["weight"])
    G = b4.build_g(X, d["algo"], d["alpha"], d["beta"], d["k"])
    cf = b4.Scorer(X, users, artists)
    b4_score = cf.rank(G, q)[1]
    r_kg, r_match, r_b4 = ranks(q, kg_only), ranks(q, match), ranks(q, b4_score)

    name = {c: kg.name[kg.index[c]] for c in q["candidates"]}
    missing = [n for n in args.names if n not in name.values()]
    if missing:
        ap.error(f"not a candidate of {args.qid}: {', '.join(missing)}")
    chosen = [c for c in q["candidates"] if name[c] in args.names] or [min(r, key=r.get) for r in (r_kg, r_match, r_b4)]
    chosen = [answer] + [c for c in dict.fromkeys(chosen) if c != answer]

    played, plays = km.row(ls.plays, 0)
    weight = dict(zip(*km.row(ls.weight, 0)))
    print(f"{args.qid} | listener {q['user_id']}: {len(played)} artists and {plays.sum():.0f} plays in 2024, "
          f"{(plays >= rd.LIKED_MIN_PLAYS).sum()} artists with at least {rd.LIKED_MIN_PLAYS} plays")
    print("played most: " + ", ".join(f"{kg.name[kg.index[a]]} [{n}]" for a, n in rd.load_liked(R, [q["user_id"]])[q["user_id"]]))
    print(f"{sum(v > 0 for v in kg_only.values())} of the 100 candidates have a path\n")
    print(f"{'candidate':34s} {'KG-only':>16s} {'KG match':>16s} {'B4':>16s}   facts")
    for c in chosen:
        i = kg.index[c]
        facts = ", ".join(str(x) for x in (kg.type[i], kg.area[i], kg.year[i] or None, "/".join(kg.genres[i]) or None) if x)
        print(f"{name[c] + (' (answer)' if c == answer else ''):34s} {r_kg[c]:>7d} ({kg_only[c]:.4f}) "
              f"{r_match[c]:>7d} ({chance[c]:.1%}) {r_b4[c]:>7d} ({b4_score[c]:.5f})   {facts}, "
              f"{kg.listeners[i]:.0f} listeners")

    print("\nKG-only: score = the sum of the candidate's paths")
    for c in chosen:
        print(f"  {name[c]}")
        print("".join(f"    {x}\n" for x in path_lines(con, R, q, c)) or "    no path\n", end="")

    print("\nKG match: the listener's weights, log2(1 + plays) / listeners^0.5 rescaled to the same total")
    for label, key in (("played most", lambda i: -dict(zip(played, plays))[i]), ("weigh most", lambda i: -weight[i])):
        print(f"  {label}: " + ", ".join(f"{kg.name[i]} [{ls.plays[0, i]:.0f} plays, {kg.listeners[i]:.0f} listeners] {weight[i]:.2f}"
                                         for i in sorted(played, key=key)[:5]))
    for c in chosen:
        print(f"  {name[c]}: score {match[c]:.3f}")
        print("    " + ", ".join(f"{f} {v:.3f}" for f, v in zip(km.FEATURES, F[0, q["candidates"].index(c)])))
        print("".join(f"    {x}\n" for x in fact_lines(kg, ls, kg.index[c])), end="")

    print(f"\nB4: score = the sum over the candidate's listeners v of (sum over shared artists a of |a|^-{d['alpha']}) / |v|^{d['beta']}")
    u = cf.uidx[int(q["user_id"])]
    for c in chosen:
        print(f"  {name[c]}")
        print("".join(f"    {x}\n" for x in b4_lines(X, G, u, cf.aidx[c], b4_score[c])), end="")

    print("\nrank of the answer in the prediction files (- = not in the top 10)")
    for path in sorted(glob.glob(f"{R}/outputs/predictions/*_val.jsonl")):
        with open(path, encoding="utf-8") as f:
            top = next((r["ranking"] for r in map(json.loads, f) if r["qid"] == args.qid), None)
        if top is not None:
            print(f"  {os.path.basename(path)[:-10]:70s} {top.index(answer) + 1 if answer in top else '-'}")


if __name__ == "__main__":
    main()
