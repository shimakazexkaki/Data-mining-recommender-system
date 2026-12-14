"""eval_subset: score a prediction file on the questions it covers, and compare two methods on the same questions.

06_evaluate.py scores ALL questions of a split and counts a missing prediction as a miss. During prompt tuning
llm_rank.py is run on a subset (--limit N), so this script scores only the questions present in the prediction file
(it says how many) using exactly the same rules as 06: first 10 items, items must be candidates, duplicates dropped.

--compare OTHER.jsonl adds a paired comparison on the questions both files cover: the difference in HR@10 and NDCG@10
(this file minus OTHER) with a 95% bootstrap interval over questions (2,000 resamples, fixed seed). If the interval
does not contain 0, the difference is unlikely to be luck.

This is an evaluation script: it reads data/answer_key/. Methods must never import it.
usage:
  python scripts/eval_subset.py . val outputs/predictions/kg_match_dated_val.jsonl kg_match_dated
  python scripts/eval_subset.py . val outputs/predictions/kg_match_dated_val.jsonl kg_match_dated --compare outputs/predictions/kg_only_val.jsonl
"""
import argparse
import json
import math
import random


def load_preds(path, cands):
    preds, problems = {}, {"unknown_qid": 0, "not_a_candidate": 0, "duplicate_items": 0}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            p = json.loads(line)
            qid = p["qid"]
            if qid not in cands:
                problems["unknown_qid"] += 1
                continue
            ranking, seen = [], set()
            for item in p["ranking"][:10]:
                if item not in cands[qid]:
                    problems["not_a_candidate"] += 1
                    continue
                if item in seen:
                    problems["duplicate_items"] += 1
                    continue
                seen.add(item)
                ranking.append(item)
            preds[qid] = ranking
    return preds, problems


def per_question(preds, answers, qids):
    hit, nd = [], []
    for q in qids:
        r = preds.get(q, [])
        rank = r.index(answers[q]) + 1 if answers[q] in r else None
        hit.append(1.0 if rank else 0.0)
        nd.append(1 / math.log2(rank + 1) if rank else 0.0)
    return hit, nd


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root")
    ap.add_argument("split", choices=["val", "test"])
    ap.add_argument("pred")
    ap.add_argument("name", nargs="?")
    ap.add_argument("--compare", help="another prediction file of the same split")
    ap.add_argument("--resamples", type=int, default=2000)
    args = ap.parse_args()
    name = args.name or args.pred.replace("\\", "/").rsplit("/", 1)[-1].rsplit(".", 1)[0]

    cands = {}
    with open(f"{args.root}/data/inputs/questions_{args.split}.jsonl", encoding="utf-8") as f:
        for line in f:
            q = json.loads(line)
            cands[q["qid"]] = set(q["candidates"])
    answers = {}
    with open(f"{args.root}/data/answer_key/answers_{args.split}.jsonl", encoding="utf-8") as f:
        for line in f:
            a = json.loads(line)
            answers[a["qid"]] = a["positive"]

    preds, problems = load_preds(args.pred, cands)
    qids = sorted(preds)
    hit, nd = per_question(preds, answers, qids)
    n = len(qids)
    hr = sum(hit) / n if n else 0.0
    res = {"method": name, "split": args.split, "questions_scored": n, "questions_in_split": len(answers),
           "HR@10": round(hr, 4), "HR@10_ci95": round(1.96 * math.sqrt(hr * (1 - hr) / n), 4) if n else None,
           "NDCG@10": round(sum(nd) / n, 4) if n else None, **problems}

    if args.compare:
        other, _ = load_preds(args.compare, cands)
        common = sorted(set(preds) & set(other))
        h1, n1 = per_question(preds, answers, common)
        h2, n2 = per_question(other, answers, common)
        dh = [a - b for a, b in zip(h1, h2)]
        dn = [a - b for a, b in zip(n1, n2)]
        rng = random.Random(2026)
        m = len(common)
        bh, bn = [], []
        for _ in range(args.resamples):
            idx = [rng.randrange(m) for _ in range(m)]
            bh.append(sum(dh[i] for i in idx) / m)
            bn.append(sum(dn[i] for i in idx) / m)
        bh.sort()
        bn.sort()
        lo, hi = int(0.025 * args.resamples), int(0.975 * args.resamples) - 1
        res["compare"] = {
            "other": args.compare, "common_questions": m,
            "HR@10_this": round(sum(h1) / m, 4), "HR@10_other": round(sum(h2) / m, 4),
            "HR@10_diff": round(sum(dh) / m, 4), "HR@10_diff_ci95": [round(bh[lo], 4), round(bh[hi], 4)],
            "NDCG@10_this": round(sum(n1) / m, 4), "NDCG@10_other": round(sum(n2) / m, 4),
            "NDCG@10_diff": round(sum(dn) / m, 4), "NDCG@10_diff_ci95": [round(bn[lo], 4), round(bn[hi], 4)],
            "this_hits_other_misses": int(sum(1 for x in dh if x > 0)),
            "other_hits_this_misses": int(sum(1 for x in dh if x < 0)),
        }
    print(json.dumps(res, ensure_ascii=False, indent=1))
    suffix = f"_vs_{args.compare.replace(chr(92), '/').rsplit('/', 1)[-1].rsplit('.', 1)[0]}" if args.compare else ""
    with open(f"{args.root}/reports/eval_subset_{name}_{args.split}{suffix}.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
