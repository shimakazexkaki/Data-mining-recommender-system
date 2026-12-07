"""kg_only_rank: the non-LLM KG baseline as a prediction file, so it can be compared question by question.

Same ranking as the KG-only ranker in kg05_check_kg.py / kg06_tune_on_validation.py: each candidate's score is the sum
of its (at most 3) path scores in kg_paths_<split><suffix>.parquet; candidates without a path score 0; ties are broken
by md5(candidate || qid). Reads only data/inputs/.
On the full validation split this reproduces kg05's numbers (strict: HR@10 0.3460, NDCG@10 0.2200).

usage:
  python scripts/kg_only_rank.py --split val                 -> outputs/predictions/kg_only_val.jsonl
  python scripts/kg_only_rank.py --split val --limit 1000 --name kg_only1000   (same subset as llm_rank.py --limit 1000)
  python scripts/kg_only_rank.py --split val --path-suffix _date --name kg_only_date
"""
import argparse
import hashlib
import json
import os
import sys

import duckdb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rank_data as rd  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=".")
    ap.add_argument("--split", required=True, choices=["val", "test"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--path-suffix", default="")
    ap.add_argument("--name", default=None)
    args = ap.parse_args()
    R, name = args.root, args.name or f"kg_only{args.path_suffix}"
    qs = rd.select_questions(rd.load_questions(R, args.split), args.limit)
    con = duckdb.connect()
    con.execute("SET enable_progress_bar=false")
    score = {(q, c): s for q, c, s in con.execute(
        f"SELECT qid, candidate, sum(score) FROM read_parquet('{R}/data/inputs/kg_paths_{args.split}{args.path_suffix}.parquet') "
        "GROUP BY 1, 2").fetchall()}
    os.makedirs(f"{R}/outputs/predictions", exist_ok=True)
    out = f"{R}/outputs/predictions/{name}_{args.split}.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        for q in sorted(qs, key=lambda x: x["qid"]):
            ranked = sorted(q["candidates"], key=lambda c: (-score.get((q["qid"], c), 0.0),
                                                           hashlib.md5((c + q["qid"]).encode()).hexdigest()))
            f.write(json.dumps({"qid": q["qid"], "ranking": ranked[:10]}) + "\n")
    print(f"{len(qs)} questions -> {out}")


if __name__ == "__main__":
    main()
