"""transe_rank: write the TransE ranking of a split with the final setting chosen by scripts/nested/n8_transe.py.

Method side: reads only the scores that transe_train.py computed from data/inputs/ (work/transe/) and the final setting
in reports/nested/transe_val.json (dim, margin, epoch, scoring). Ranks the 100 candidates of every question by the
score, ties by md5(candidate || qid) as kg_only_rank.py (candidates without a vector have -inf, so they come last), and
writes the top 10 as outputs/predictions/transe_<split>.jsonl (transe_<split>_s<seed>.jsonl for a seed other than
2026, the seed of the validation run).
usage:
  python scripts/transe_rank.py --split val
  test: scripts/run_transe_test.sh (trains the final setting on the test cut with each seed, then
  python scripts/transe_rank.py --split test --seed S)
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
    ap.add_argument("--seed", type=int, default=2026, help="the seed of the transe_train.py run (2026 = validation's)")
    args = ap.parse_args()
    with open(args.settings, encoding="utf-8") as f:
        final = json.load(f)["final"]
    sfx = "" if args.seed == 2026 else f"_s{args.seed}"
    run = os.path.join(ROOT, "work", "transe", f"{args.split}_d{final['dim']}_m{float(final['margin']):g}{sfx}")
    path = os.path.join(run, f"scores_ep{int(final['epoch']):03d}.npz")
    if not os.path.exists(path):
        raise SystemExit(f"missing {path}: run transe_train.py --split {args.split} --dim {final['dim']} "
                         f"--margin {final['margin']:g} --epochs {final['epoch']} --eval-every {final['epoch']} --seed {args.seed}")
    z = np.load(path)
    S, qids = z[final["scoring"]], [str(x) for x in z["qids"]]
    with open(os.path.join(ROOT, "data", "inputs", f"questions_{args.split}.jsonl"), encoding="utf-8") as f:
        qs = [json.loads(line) for line in f if line.strip()]
    assert [q["qid"] for q in qs] == qids, "the scores are not in the order of the questions file"
    out = os.path.join(ROOT, "outputs", "predictions", f"transe_{args.split}{sfx}.jsonl")
    with open(out, "w", encoding="utf-8") as f:
        for q, s in zip(qs, S):
            order = sorted(range(100), key=lambda j: (-float(s[j]), hashlib.md5((q["candidates"][j] + q["qid"]).encode()).hexdigest()))
            f.write(json.dumps({"qid": q["qid"], "ranking": [q["candidates"][j] for j in order[:10]]}) + "\n")
    print(f"{len(qs):,} questions -> {out} (setting: {final}, seed {args.seed})")


if __name__ == "__main__":
    main()
