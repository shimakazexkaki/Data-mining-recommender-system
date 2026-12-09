"""transe_rank: write the TransE ranking of a split with the final setting chosen by scripts/nested/n8_transe.py.

Method side: reads only the scores that transe_train.py computed from data/inputs/ (work/transe/) and the final setting
in reports/nested/transe_val.json (dim, margin, epoch, scoring). Ranks the 100 candidates of every question by the
score, ties by md5(candidate || qid) as kg_only_rank.py (candidates without a vector have -inf, so they come last), and
writes the top 10 as outputs/predictions/transe_<split>.jsonl.
usage:
  python scripts/transe_rank.py --split val
  test, only after the setting is final: python scripts/transe_train.py --split test --dim D --margin M --epochs E
  --eval-every E (the final setting's values), then python scripts/transe_rank.py --split test
"""
import argparse
import hashlib
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--settings", default=os.path.join(ROOT, "reports", "nested", "transe_val.json"))
    args = ap.parse_args()
    with open(args.settings, encoding="utf-8") as f:
        final = json.load(f)["final"]
    run = os.path.join(ROOT, "work", "transe", f"{args.split}_d{final['dim']}_m{float(final['margin']):g}")
    path = os.path.join(run, f"scores_ep{int(final['epoch']):03d}.npz")
    if not os.path.exists(path):
        raise SystemExit(f"missing {path}: run transe_train.py --split {args.split} --dim {final['dim']} "
                         f"--margin {final['margin']:g} --epochs {final['epoch']} --eval-every {final['epoch']}")
    z = np.load(path)
    S, qids = z[final["scoring"]], [str(x) for x in z["qids"]]
    with open(os.path.join(ROOT, "data", "inputs", f"questions_{args.split}.jsonl"), encoding="utf-8") as f:
        qs = [json.loads(line) for line in f if line.strip()]
    assert [q["qid"] for q in qs] == qids, "the scores are not in the order of the questions file"
    out = os.path.join(ROOT, "outputs", "predictions", f"transe_{args.split}.jsonl")
    with open(out, "w", encoding="utf-8") as f:
        for q, s in zip(qs, S):
            order = sorted(range(100), key=lambda j: (-float(s[j]), hashlib.md5((q["candidates"][j] + q["qid"]).encode()).hexdigest()))
            f.write(json.dumps({"qid": q["qid"], "ranking": [q["candidates"][j] for j in order[:10]]}) + "\n")
    print(f"{len(qs):,} questions -> {out} (setting: {final})")


if __name__ == "__main__":
    main()
