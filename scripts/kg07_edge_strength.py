"""kg07: how strong is each kind of KG link? (the numbers behind llm_rank.py --path-strength)

For every group of paths in llm_rank.EDGE_GROUPS it compares how often the ANSWER has such a path with how often a
WRONG option has one:  lift = (share of answers with a path of the group) / (share of wrong options with one).
A candidate counts once per group, however many paths of that group it has; each path goes to the first group that
matches it, exactly as in llm_rank.py.

Measured only on the validation questions that are NOT in the dev subset (the first --dev questions of
rank_data.select_questions, i.e. what llm_rank.py / kg_only_rank.py use with --limit 1000), so dev results are never
scored on the questions the numbers came from. Test answers are never read. Like kg06, this is a tuning script: it
reads data/answer_key/answers_val.jsonl; the methods themselves only use the rounded numbers written in llm_rank.py.

usage:  python scripts/kg07_edge_strength.py [--root .] [--dev 1000]
output: a table on screen (measured lift next to the tag llm_rank.py shows) and reports/kg07_edge_strength_val.json
"""
import argparse
import json
import os
import sys
from collections import defaultdict

import duckdb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rank_data as rd  # noqa: E402
from llm_rank import EDGE_GROUPS  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=".", help="HW3 folder (default: current folder)")
    ap.add_argument("--dev", type=int, default=1000, help="size of the dev subset to leave out (default 1000)")
    args = ap.parse_args()
    R = args.root
    allq = rd.load_questions(R, "val")
    dev = {q["qid"] for q in rd.select_questions(allq, args.dev)}
    rest = [q for q in allq if q["qid"] not in dev]
    keep = {q["qid"] for q in rest}
    answer = {}
    with open(f"{R}/data/answer_key/answers_val.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["qid"] in keep:
                answer[r["qid"]] = r["positive"]

    con = duckdb.connect()
    con.execute("SET enable_progress_bar=false")
    rows = con.execute(f"SELECT qid, candidate, via, rel1, rel2 FROM read_parquet('{R}/data/inputs/kg_paths_val.parquet')"
                       ).fetchall()
    members = defaultdict(set)  # group name -> {(qid, candidate)}
    for qid, c, via, r1, r2 in rows:
        if qid not in keep:
            continue
        for name, test, _ in EDGE_GROUPS:
            if test(via, r1, r2):
                members[name].add((qid, c))
                break

    n_answers = len(rest)
    n_wrong = sum(len(q["candidates"]) - 1 for q in rest)
    out = []
    print(f"{len(rest)} validation questions outside the dev {args.dev} ({n_answers} answers, {n_wrong} wrong options)")
    print(f"{'group':58s} {'answers':>8s} {'wrong':>8s} {'lift':>6s}   tag in llm_rank.py")
    for name, _, tag in EDGE_GROUPS:
        a = sum(1 for qid, c in members[name] if answer.get(qid) == c)
        w = len(members[name]) - a
        lift = (a / n_answers) / (w / n_wrong) if w else None
        out.append({"group": name, "tag": tag, "answers_with": a, "wrong_with": w,
                    "share_of_answers": round(a / n_answers, 5), "share_of_wrong": round(w / n_wrong, 6),
                    "lift": None if lift is None else round(lift, 2)})
        shown = "-" if lift is None else f"x{lift:.1f}"
        note = "   (fewer than 10 answers: not a reliable estimate)" if a < 10 else ""
        print(f"{name:58s} {a:8d} {w:8d} {shown:>6s}   {tag}{note}")
    os.makedirs(f"{R}/reports", exist_ok=True)
    path = f"{R}/reports/kg07_edge_strength_val.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"questions": len(rest), "left_out_dev": args.dev, "groups": out}, f, indent=1, ensure_ascii=False)
    print(f"-> {path}")


if __name__ == "__main__":
    main()
