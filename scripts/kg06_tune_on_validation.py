"""kg06: choose the hub thresholds of kg04 on VALIDATION only.

For each (D_ARTIST, D_LABEL) it builds validation paths and scores a KG-only ranker (candidates sorted by the
sum of their top-3 path scores, no LLM). The setting with the best validation NDCG@10 is used for the main KG.
Test answers are never read here.
usage: python kg06_tune_on_validation.py <root> <mode>
"""
import json, os, subprocess, sys
import duckdb

ROOT, MODE = sys.argv[1], sys.argv[2]
HERE = os.path.dirname(os.path.abspath(__file__))
res = []
for da in (50, 100, 300):
    for dl in (50, 100, 200, 500, 2000):
        suf = f"_tune_a{da}_l{dl}"
        subprocess.run([sys.executable, "-I", f"{HERE}/kg04_find_paths.py", ROOT, MODE, str(da), str(dl), "", suf, "val"],
                       check=True, capture_output=True)
        con = duckdb.connect()
        con.execute("SET enable_progress_bar=false")
        hr, nd, cov = con.execute(f"""
            WITH q AS (SELECT qid, unnest(candidates) AS cand FROM read_json('{ROOT}/data/inputs/questions_val.jsonl',
                       columns={{'qid': 'VARCHAR', 'split': 'VARCHAR', 'user_id': 'BIGINT', 'candidates': 'VARCHAR[]', 'seed': 'INTEGER'}})),
            a AS (SELECT * FROM read_json('{ROOT}/data/answer_key/answers_val.jsonl', columns={{'qid': 'VARCHAR', 'positive': 'VARCHAR', 'pos_listeners': 'INTEGER'}})),
            s AS (SELECT qid, candidate AS cand, sum(score) AS sc FROM read_parquet('{ROOT}/data/inputs/kg_paths_val{suf}.parquet') GROUP BY 1, 2),
            f AS (SELECT q.qid, q.cand, q.cand = a.positive AS is_answer, coalesce(s.sc, 0) AS sc FROM q JOIN a USING (qid) LEFT JOIN s USING (qid, cand)),
            r AS (SELECT *, row_number() OVER (PARTITION BY qid ORDER BY sc DESC, md5(cand || qid)) AS rk FROM f)
            SELECT avg((rk <= 10)::INT) FILTER (WHERE is_answer), avg(CASE WHEN rk <= 10 THEN 1 / log2(rk + 1) ELSE 0 END) FILTER (WHERE is_answer),
                   avg((sc > 0)::INT) FROM r""").fetchone()
        os.remove(f"{ROOT}/data/inputs/kg_paths_val{suf}.parquet")
        res.append({"D_ARTIST": da, "D_LABEL": dl, "val_HR@10": round(hr, 4), "val_NDCG@10": round(nd, 4), "candidates_with_path": round(cov, 4)})
        print(json.dumps(res[-1]), flush=True)
best = max(res, key=lambda r: (r["val_NDCG@10"], -r["D_LABEL"], -r["D_ARTIST"]))
json.dump({"mode": MODE, "grid": res, "best": best}, open(f"{ROOT}/reports/kg_tuning_{MODE}.json", "w"), indent=1)
print("best:", best)
