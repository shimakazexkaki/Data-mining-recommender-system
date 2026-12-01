"""Step 6: score a method's predictions against the answer key.

Prediction file (one JSON object per line, one line per question):
  {"qid": "test-00001", "ranking": ["<mbid>", ... up to 10, best first], "reasons": ["...", ...]}   # reasons optional
Rules the evaluator enforces:
  - only the first 10 items count; items must come from that question's 100 candidates; no duplicates
  - a question with no prediction line counts as a miss (score 0) and is reported
Metrics: HR@10 (answer in the top 10?) and NDCG@10 (1 / log2(rank + 1) if the answer is at rank <= 10, else 0).
usage: python 06_evaluate.py <root> <split: val|test> <predictions.jsonl> [name]
"""
import json, math, sys

ROOT, SPLIT, PRED = sys.argv[1], sys.argv[2], sys.argv[3]
NAME = sys.argv[4] if len(sys.argv) > 4 else PRED.rsplit("/", 1)[-1].rsplit(".", 1)[0]
cands = {}
for line in open(f"{ROOT}/data/inputs/questions_{SPLIT}.jsonl", encoding="utf-8"):
    q = json.loads(line)
    cands[q["qid"]] = set(q["candidates"])
answers = {}
for line in open(f"{ROOT}/data/answer_key/answers_{SPLIT}.jsonl", encoding="utf-8"):
    a = json.loads(line)
    answers[a["qid"]] = a["positive"]

preds, problems = {}, {"unknown_qid": 0, "not_a_candidate": 0, "duplicate_items": 0}
for line in open(PRED, encoding="utf-8"):
    p = json.loads(line)
    qid = p["qid"]
    if qid not in answers:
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

hits, ndcg = [], []
for qid, pos in answers.items():
    r = preds.get(qid, [])
    rank = r.index(pos) + 1 if pos in r else None
    hits.append(1.0 if rank else 0.0)
    ndcg.append(1 / math.log2(rank + 1) if rank else 0.0)
n = len(answers)
hr, nd = sum(hits) / n, sum(ndcg) / n
res = {"method": NAME, "split": SPLIT, "questions": n, "missing_predictions": n - len(preds),
       "HR@10": round(hr, 4), "HR@10_ci95": round(1.96 * math.sqrt(hr * (1 - hr) / n), 4), "NDCG@10": round(nd, 4), **problems}
print(json.dumps(res))
json.dump(res, open(f"{ROOT}/reports/eval_{NAME}_{SPLIT}.json", "w"), indent=1)
