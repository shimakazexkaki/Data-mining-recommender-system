"""Step 5: check that the question files are correct and fair, and write reports/question_checks.md.

Checks (each should be 0 violations):
  1. structure      every question has 100 distinct candidates and the answer appears exactly once
  2. answer is new  the answer was never heard (primary or featured) before its period and was played >= 5 times in it
  3. no false wrong options  the user never heard any of the 99 wrong options (primary or featured), in any period
  4. all cold       every candidate is a cold artist
  5. same bucket    every wrong option is in the same popularity bucket as the answer
                    (bucket recomputed here independently: exact listeners x plays quartile)
Fairness (simple rankers that know nothing about the user):
  Random   -> HR@10 should be about 10%, NDCG@10 about 0.045
  MostPop  -> should be close to Random; if clearly higher, popularity still leaks the answer
  KG-rich  -> ranks by number of KG edges; if clearly higher than Random, "artists with more KG data"
              are more often answers, and a KG method could win without personalising
usage: python 05_check_questions.py <root> [kg_degree.parquet]
"""
import json, math, sys
import duckdb

ROOT = sys.argv[1]
KG = sys.argv[2] if len(sys.argv) > 2 else None
INP, KEY = f"{ROOT}/data/inputs", f"{ROOT}/data/answer_key"
con = duckdb.connect()
con.execute("SET enable_progress_bar=false; SET memory_limit='5GB'; SET threads=2")
con.execute(f"CREATE TABLE periods AS SELECT * FROM read_parquet('{KEY}/user_artist_periods/*.parquet')")
con.execute(f"CREATE TABLE pop AS SELECT * FROM read_parquet('{INP}/artist_popularity_2024.parquet')")
con.execute(f"""CREATE TABLE cb AS SELECT artist, listeners_2024::VARCHAR || '|q' || ntile(4) OVER (PARTITION BY listeners_2024 ORDER BY plays_2024, artist) AS bucket
    FROM (SELECT artist, plays_2024, listeners_2024, CASE WHEN listeners_2024 = 3 THEN '3' WHEN listeners_2024 = 4 THEN '4' WHEN listeners_2024 <= 6 THEN '5-6'
          WHEN listeners_2024 <= 9 THEN '7-9' WHEN listeners_2024 <= 14 THEN '10-14' ELSE '15+' END AS lb FROM pop WHERE popularity_class = 'cold')""")
con.execute(f"CREATE TABLE kg AS SELECT * FROM read_parquet('{KG}')" if KG else "CREATE TABLE kg (artist VARCHAR, kg_edges INT)")
one = lambda sql: con.execute(sql).fetchone()
RAND_HR, RAND_NDCG = 0.10, sum(1 / math.log2(r + 1) for r in range(1, 11)) / 100
R = {}
for split in ("val", "test"):
    con.execute(f"""CREATE OR REPLACE TABLE q AS SELECT * FROM read_json('{INP}/questions_{split}.jsonl',
        columns={{'qid': 'VARCHAR', 'split': 'VARCHAR', 'user_id': 'BIGINT', 'candidates': 'VARCHAR[]', 'seed': 'INTEGER'}})""")
    con.execute(f"""CREATE OR REPLACE TABLE a AS SELECT * FROM read_json('{KEY}/answers_{split}.jsonl',
        columns={{'qid': 'VARCHAR', 'positive': 'VARCHAR', 'pos_listeners': 'INTEGER'}})""")
    con.execute("""CREATE OR REPLACE TABLE c AS
        SELECT q.qid, q.user_id, unnest(q.candidates) AS artist FROM q""")
    con.execute("""CREATE OR REPLACE TABLE f AS
        SELECT c.qid, c.user_id, c.artist, (c.artist = a.positive) AS is_pos, a.pos_listeners,
               p.listeners_2024, p.plays_2024, p.popularity_class, coalesce(k.kg_edges, 0) AS kg_edges
        FROM c JOIN a USING (qid) LEFT JOIN pop p USING (artist) LEFT JOIN kg k USING (artist)""")
    r = {"questions": one("SELECT count(*) FROM q")[0]}
    # 1. structure
    r["bad_structure"] = one("""SELECT count(*) FROM (SELECT qid, count(*) n, count(DISTINCT artist) d, sum(is_pos::INT) s
                                FROM f GROUP BY 1) WHERE n <> 100 OR d <> 100 OR s <> 1""")[0]
    # 2. answer is really new and really liked
    cond = ("p.plays_lookback = 0 AND p.plays_2024 = 0 AND p.feat_lookback = 0 AND p.feat_2024 = 0 AND p.plays_2025h1 >= 5" if split == "val" else
            "p.plays_lookback = 0 AND p.plays_2024 = 0 AND p.plays_2025h1 = 0 AND p.feat_lookback = 0 AND p.feat_2024 = 0 AND p.feat_2025h1 = 0 AND p.plays_2025h2 >= 5")
    r["bad_answers"] = one(f"""SELECT count(*) FROM a JOIN q USING (qid)
                               LEFT JOIN periods p ON p.user_id = q.user_id AND p.artist = a.positive
                               WHERE p.artist IS NULL OR NOT ({cond})""")[0]
    # 3. wrong options never played by the user
    r["wrong_options_user_played"] = one("""SELECT count(*) FROM f JOIN periods h ON h.user_id = f.user_id AND h.artist = f.artist
                                            WHERE NOT f.is_pos""")[0]
    # 4. all candidates cold
    r["non_cold_candidates"] = one("SELECT count(*) FROM f WHERE popularity_class IS DISTINCT FROM 'cold'")[0]
    # 5. same popularity bucket as the answer
    r["bucket_mismatch"] = one("""SELECT count(*) FROM f JOIN cb USING (artist) JOIN a USING (qid) JOIN cb pb ON pb.artist = a.positive
                                  WHERE NOT f.is_pos AND cb.bucket <> pb.bucket""")[0]
    # fairness: simple rankers
    con.execute("""CREATE OR REPLACE TABLE rk AS SELECT qid, is_pos,
        row_number() OVER (PARTITION BY qid ORDER BY md5(artist || qid || 'random')) AS r_random,
        row_number() OVER (PARTITION BY qid ORDER BY listeners_2024 DESC, plays_2024 DESC, md5(artist || qid)) AS r_mostpop,
        row_number() OVER (PARTITION BY qid ORDER BY kg_edges DESC, md5(artist || qid || 'kg')) AS r_kgrich
        FROM f""")
    for m in ("random", "mostpop", "kgrich"):
        hr, ndcg, n = one(f"""SELECT avg((r_{m} <= 10)::INT), avg(CASE WHEN r_{m} <= 10 THEN 1 / log2(r_{m} + 1) ELSE 0 END), count(*)
                              FROM rk WHERE is_pos""")
        r[f"{m}_HR@10"], r[f"{m}_NDCG@10"] = round(hr, 4), round(ndcg, 4)
        r[f"{m}_HR@10_ci95"] = round(1.96 * math.sqrt(hr * (1 - hr) / n), 4)
    # answers vs wrong options
    r["answer_vs_wrong"] = [dict(zip(["is_answer", "avg_listeners", "avg_plays_2024", "avg_kg_edges", "median_kg_edges", "share_kg_edges>0"], x))
                            for x in con.execute("""SELECT is_pos, round(avg(listeners_2024), 2), round(avg(plays_2024), 1), round(avg(kg_edges), 2),
                                median(kg_edges), round(avg((kg_edges > 0)::INT), 3) FROM f GROUP BY 1 ORDER BY 1 DESC""").fetchall()]
    R[split] = r
    print(split, json.dumps(r, default=str), flush=True)

json.dump(R, open(f"{ROOT}/reports/question_checks.json", "w"), indent=1, default=str)
lines = ["# 測試題檢查結果", "", f"由 `scripts/05_check_questions.py` 產生。隨機猜測的期望值：HR@10 = {RAND_HR:.2f}、NDCG@10 = {RAND_NDCG:.4f}。", ""]
lines += ["| 項目 | validation | test |", "|---|---|---|"]
labels = [("questions", "題數"), ("bad_structure", "結構錯誤（候選不是 100 個、有重複、答案不是剛好 1 個）"),
          ("bad_answers", "答案不合格（以前聽過——含客串——或聽不到 5 次）"), ("wrong_options_user_played", "錯誤選項其實是使用者聽過的（含客串）"),
          ("non_cold_candidates", "候選不是冷門歌手"), ("bucket_mismatch", "錯誤選項和答案不在同一個熱門度區間"),
          ("random_HR@10", "Random HR@10"), ("mostpop_HR@10", "MostPop HR@10"), ("kgrich_HR@10", "KG-rich HR@10"),
          ("random_NDCG@10", "Random NDCG@10"), ("mostpop_NDCG@10", "MostPop NDCG@10"), ("kgrich_NDCG@10", "KG-rich NDCG@10")]
for k, name in labels:
    lines.append(f"| {name} | {R['val'][k]} | {R['test'][k]} |")
lines += ["", "HR@10 的 95% 信賴區間半寬約 ±" + str(R["test"]["random_HR@10_ci95"]) + "（test）。", "",
          "## 答案 vs 錯誤選項", "", "| split | 是答案 | 平均聽眾 | 平均 2024 播放 | 平均 KG 邊數 | KG 邊數中位數 | 至少 1 條邊 |", "|---|---|---|---|---|---|---|"]
for s in ("val", "test"):
    for x in R[s]["answer_vs_wrong"]:
        lines.append(f"| {s} | {'是' if x['is_answer'] else '否'} | {x['avg_listeners']} | {x['avg_plays_2024']} | {x['avg_kg_edges']} | {x['median_kg_edges']} | {x['share_kg_edges>0']} |")
open(f"{ROOT}/reports/question_checks.md", "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("wrote reports/question_checks.md")
