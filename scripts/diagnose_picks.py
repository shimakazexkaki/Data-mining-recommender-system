"""diagnose_picks: what kind of candidates does each method pick? (evaluation / analysis only)

For each prediction file outputs/predictions/<name>_<split>.jsonl:
  picks w/ path         share of the 10 picks that have at least one KG path (KG-only is ~90%)
  picks in pos 1-10     share of the picks that are among the first 10 candidates of the question's own (random)
                        order; ~10% means no position bias. Not meaningful for --order kg runs (shown order differs).
  HR, ans has path      HR@10 on questions whose answer has a KG path
  HR, ans no path       HR@10 on questions whose answer has no KG path
This is an analysis script: it reads data/answer_key/. Methods must never import it.

usage:
  python scripts/diagnose_picks.py . val b1 b2 b3 attrs main kg_only1000 b4_1000
  -> printed table + reports/diagnose_picks_<split>.md
"""
import json
import os
import sys

import duckdb


def main():
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    R, split, names = sys.argv[1], sys.argv[2], sys.argv[3:]
    qs = {}
    with open(f"{R}/data/inputs/questions_{split}.jsonl", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                q = json.loads(line)
                qs[q["qid"]] = q
    ans = {}
    with open(f"{R}/data/answer_key/answers_{split}.jsonl", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                a = json.loads(line)
                ans[a["qid"]] = a["positive"]
    P = set(duckdb.sql(f"SELECT DISTINCT qid, candidate FROM read_parquet('{R}/data/inputs/kg_paths_{split}.parquet')")
            .fetchall())

    head = "| method | questions | HR@10 | picks w/ path | picks in pos 1-10 | HR, ans has path | HR, ans no path |"
    lines = [head, "|---|---|---|---|---|---|---|"]
    for m in names:
        p = f"{R}/outputs/predictions/{m}_{split}.jsonl"
        if not os.path.exists(p):
            print(f"skip {m}: {p} not found")
            continue
        with open(p, encoding="utf-8") as f:
            preds = {d["qid"]: d["ranking"][:10] for d in map(json.loads, filter(str.strip, f))}
        n = len(preds)
        hit = wp = early = 0.0
        hp, hn = [0, 0], [0, 0]
        for q, r in preds.items():
            c, a = qs[q]["candidates"], ans[q]
            h = a in r
            hit += h
            wp += sum((q, x) in P for x in r) / 10
            early += sum(c.index(x) < 10 for x in r if x in c) / 10
            t = hp if (q, a) in P else hn
            t[0] += h
            t[1] += 1
        lines.append(f"| {m} | {n} | {hit / n:.3f} | {wp / n:.0%} | {early / n:.0%} | "
                     f"{hp[0] / max(1, hp[1]):.3f} (n={hp[1]}) | {hn[0] / max(1, hn[1]):.3f} (n={hn[1]}) |")
    print("\n".join(lines))
    os.makedirs(f"{R}/reports", exist_ok=True)
    with open(f"{R}/reports/diagnose_picks_{split}.md", "w", encoding="utf-8") as f:
        f.write(f"# What each method picks ({split})\n\n" + "\n".join(lines) + "\n\n"
                "Each method is scored only on the questions in its prediction file; compare methods run on the same "
                "subset. 'picks in pos 1-10' uses the question's own random order (~10% = no position bias).\n")


if __name__ == "__main__":
    main()
