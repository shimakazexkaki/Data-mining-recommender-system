"""Baselines that ignore the user: B5 MostPop (most 2024 listeners among the candidates) and Random.

They also serve as a fairness check of the questions: because wrong options are matched to the answer on
popularity, both should score close to 10% HR@10. They double as examples of the prediction file format.
usage: python b5_mostpop_random.py <root> <split>
"""
import hashlib, json, os, sys
import pyarrow.parquet as pq

ROOT, SPLIT = sys.argv[1], sys.argv[2]
OUT = f"{ROOT}/outputs/predictions"
os.makedirs(OUT, exist_ok=True)
pop = pq.read_table(f"{ROOT}/data/inputs/artist_popularity_2024.parquet", columns=["artist", "listeners_2024", "plays_2024"]).to_pydict()
pop = {a: (l, p) for a, l, p in zip(pop["artist"], pop["listeners_2024"], pop["plays_2024"])}
h = lambda s: hashlib.md5(s.encode()).hexdigest()

with open(f"{OUT}/b5_mostpop_{SPLIT}.jsonl", "w") as fm, open(f"{OUT}/random_{SPLIT}.jsonl", "w") as fr:
    for line in open(f"{ROOT}/data/inputs/questions_{SPLIT}.jsonl", encoding="utf-8"):
        q = json.loads(line)
        c = q["candidates"]
        mostpop = sorted(c, key=lambda a: (-pop[a][0], -pop[a][1], h(a + q["qid"])))[:10]
        rand = sorted(c, key=lambda a: h(a + q["qid"] + "random"))[:10]
        fm.write(json.dumps({"qid": q["qid"], "ranking": mostpop}) + "\n")
        fr.write(json.dumps({"qid": q["qid"], "ranking": rand}) + "\n")
print("wrote", OUT)
