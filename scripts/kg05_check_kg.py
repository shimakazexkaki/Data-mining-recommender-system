"""kg05: check the KG and the paths, and write reports/kg_checks.md + reports/kg_path_examples.md.

What is checked
  1. coverage   share of cold artists with each kind of edge, under both time filters (ok_date / ok_strict) and both cut
                dates (test start 2025-07-01: ok_*; validation start 2025-01-01: ok_*_val)
  2. leakage    no kept edge can be dated after the start of the split that uses it; how many edges the
                validation cut removes on top of the test cut
  3. paths      share of candidates that get >= 1 path, answers vs wrong options, per path type and relation.
                Answer-dependent numbers use VALIDATION only: test answers are not looked at before the final run.
  4. a KG-only ranker on validation (rank candidates by their best path score) -> how much signal the paths carry
  5. 15 random validation paths with names, for a human to read
usage: python kg05_check_kg.py <root> <paths_suffix_strict> <paths_suffix_date>
"""
import json, math, sys
import duckdb

ROOT = sys.argv[1].replace("\\", "/")
SUF = {"strict": sys.argv[2] if len(sys.argv) > 2 else "", "date": sys.argv[3] if len(sys.argv) > 3 else "_date"}
INP, KEY, KG = f"{ROOT}/data/inputs", f"{ROOT}/data/answer_key", f"{ROOT}/data/inputs/kg"
con = duckdb.connect()
con.execute("SET enable_progress_bar=false; SET memory_limit='5GB'; SET threads=2")
one = lambda sql: con.execute(sql).fetchone()
R = {}
con.execute(f"CREATE VIEW ea AS SELECT * FROM read_parquet('{KG}/edges_artist/*.parquet')")
con.execute(f"CREATE VIEW el AS SELECT * FROM read_parquet('{KG}/edges_label/*.parquet')")
con.execute(f"CREATE VIEW attrs AS SELECT * FROM read_parquet('{KG}/artist_attributes.parquet')")
con.execute(f"CREATE TABLE cold AS SELECT artist FROM read_parquet('{INP}/artist_popularity_2024.parquet') WHERE popularity_class = 'cold'")

# 1. coverage of cold artists
for mode in ("date", "strict", "date_val", "strict_val"):
    ok = f"ok_{mode}"
    R[f"coverage_cold_{mode}"] = dict(zip(
        ["n", "member_of", "collaboration", "co_credited", "any_artist_rel", "label", "area", "genre",
         "doc_def_member_collab_label_area", "no_area_member_collab_label", "any_relation_incl_cocredit"],
        one(f"""WITH f AS (SELECT c.artist,
              EXISTS (SELECT 1 FROM ea WHERE ea.src = c.artist AND {ok} AND rel = 'member_of') AS mem,
              EXISTS (SELECT 1 FROM ea WHERE ea.src = c.artist AND {ok} AND rel = 'collaboration') AS col,
              EXISTS (SELECT 1 FROM ea WHERE ea.src = c.artist AND {ok} AND rel = 'co_credited') AS coc,
              EXISTS (SELECT 1 FROM ea WHERE ea.src = c.artist AND {ok} AND rel <> 'co_credited') AS anyrel,
              EXISTS (SELECT 1 FROM el WHERE el.artist = c.artist AND {ok}) AS lab,
              coalesce(a.area IS NOT NULL, false) AS area, coalesce(a.genres IS NOT NULL, false) AS genre
              FROM cold c LEFT JOIN attrs a USING (artist))
            SELECT count(*), avg(mem::INT), avg(col::INT), avg(coc::INT), avg(anyrel::INT), avg(lab::INT), avg(area::INT), avg(genre::INT),
                   avg((mem OR col OR lab OR area)::INT), avg((mem OR col OR lab)::INT), avg((anyrel OR coc OR lab)::INT) FROM f""")))
# 2. leakage
R["leakage"] = dict(
    artist_edges_kept_with_begin_after_2025=one("SELECT count(*) FROM ea WHERE ok_date AND begin_year > 2025")[0],
    artist_edges_dated=one("SELECT avg((begin_year IS NOT NULL)::INT) FROM ea WHERE source = 'musicbrainz'")[0],
    artist_edges_dropped_by_strict=one("SELECT avg((ok_date AND NOT ok_strict)::INT) FROM ea WHERE source = 'musicbrainz'")[0],
    label_edges_dropped_by_strict=one("SELECT avg((ok_date AND NOT ok_strict)::INT) FROM el")[0],
    val_artist_edges_kept_with_begin_2025_or_later=one("SELECT count(*) FROM ea WHERE ok_date_val AND begin_year >= 2025")[0],
    artist_edges_dropped_by_val_cut=one("SELECT avg((ok_strict AND NOT ok_strict_val)::INT) FROM ea WHERE source = 'musicbrainz'")[0],
    label_edges_dropped_by_val_cut=one("SELECT avg((ok_strict AND NOT ok_strict_val)::INT) FROM el")[0])

# 3./4. paths
con.execute(f"CREATE TABLE ans AS SELECT * FROM read_json('{KEY}/answers_val.jsonl', columns={{'qid': 'VARCHAR', 'positive': 'VARCHAR', 'pos_listeners': 'INTEGER'}})")
for mode in ("strict", "date"):
    for split in ("val", "test"):
        con.execute(f"""CREATE OR REPLACE TABLE qc_{split} AS SELECT qid, unnest(candidates) AS cand
            FROM read_json('{INP}/questions_{split}.jsonl', columns={{'qid': 'VARCHAR', 'split': 'VARCHAR', 'user_id': 'BIGINT', 'candidates': 'VARCHAR[]', 'seed': 'INTEGER'}})""")
        con.execute(f"CREATE OR REPLACE TABLE p_{split} AS SELECT * FROM read_parquet('{INP}/kg_paths_{split}{SUF[mode]}.parquet')")
        R[f"paths_{mode}_{split}_candidates_with_path"] = one(f"""SELECT avg((p.qid IS NOT NULL)::INT) FROM qc_{split} q
            LEFT JOIN (SELECT DISTINCT qid, candidate FROM p_{split}) p ON p.qid = q.qid AND p.candidate = q.cand""")[0]
    # validation only: answers vs wrong options
    con.execute("""CREATE OR REPLACE TABLE f AS
        SELECT q.qid, q.cand, (q.cand = a.positive) AS is_answer,
               coalesce(max(p.score), 0) AS best, coalesce(sum(p.score), 0) AS top3,
               bool_or(p.via = 'direct') AS v_direct, bool_or(p.via = 'artist') AS v_artist, bool_or(p.via = 'label') AS v_label,
               bool_or(p.qid IS NOT NULL) AS any_path,
               bool_or('member_of' IN (p.rel1, p.rel2)) AS r_member, bool_or('collaboration' IN (p.rel1, p.rel2)) AS r_collab,
               bool_or('co_credited' IN (p.rel1, p.rel2)) AS r_cocredit, bool_or(p.via = 'label') AS r_label,
               bool_or('other' IN (p.rel1, p.rel2)) AS r_other
        FROM qc_val q JOIN ans a USING (qid) LEFT JOIN p_val p ON p.qid = q.qid AND p.candidate = q.cand
        GROUP BY 1, 2, 3""")
    rows = con.execute("""SELECT is_answer, count(*), avg(coalesce(any_path, false)::INT), avg(coalesce(v_direct, false)::INT),
            avg(coalesce(v_artist, false)::INT), avg(coalesce(v_label, false)::INT), avg(coalesce(r_member, false)::INT),
            avg(coalesce(r_collab, false)::INT), avg(coalesce(r_cocredit, false)::INT), avg(coalesce(r_label, false)::INT),
            avg(coalesce(r_other, false)::INT) FROM f GROUP BY 1 ORDER BY 1 DESC""").fetchall()
    cols = ["is_answer", "n", "any_path", "via_direct", "via_artist", "via_label", "rel_member_of", "rel_collaboration",
            "rel_co_credited", "rel_label", "rel_other"]
    R[f"val_paths_{mode}"] = [dict(zip(cols, r)) for r in rows]
    hr, nd = one("""WITH r AS (SELECT qid, is_answer, row_number() OVER (PARTITION BY qid ORDER BY top3 DESC, md5(cand || qid)) AS rk FROM f)
                    SELECT avg((rk <= 10)::INT), avg(CASE WHEN rk <= 10 THEN 1 / log2(rk + 1) ELSE 0 END) FROM r WHERE is_answer""")
    R[f"val_kg_only_ranker_{mode}"] = {"HR@10": round(hr, 4), "NDCG@10": round(nd, 4)}
    print(mode, json.dumps(R[f"val_paths_{mode}"]), R[f"val_kg_only_ranker_{mode}"], flush=True)

# 5. examples (strict = main KG), validation
ex = con.execute(f"""SELECT qid, path_rank, via, path_text FROM read_parquet('{INP}/kg_paths_val{SUF['strict']}.parquet')
                    ORDER BY md5(qid || candidate || path_rank::VARCHAR || 'examples') LIMIT 15""").fetchall()
json.dump(R, open(f"{ROOT}/reports/kg_checks.json", "w", encoding="utf-8"), indent=1, default=str)
pct = lambda x: f"{100 * x:.1f}%"
L = ["# KG 檢查結果", "", "由 `scripts/kg05_check_kg.py` 產生。和答案有關的數字只用 validation；test 的答案要等最後才看。", "",
     "## 1. 冷門歌手的 KG 覆蓋率", "",
     "test 用的截止日是 2025-07-01（`ok_*`），validation 用 2025-01-01（`ok_*_val`）。", "",
     "| 關係 | 日期（test） | 嚴格（test） | 日期（validation） | 嚴格（validation） |", "|---|---|---|---|---|"]
names = {"member_of": "團員類", "collaboration": "合作類", "co_credited": "共同掛名", "any_artist_rel": "任一 MusicBrainz 歌手關係",
         "label": "廠牌", "area": "地區", "genre": "類型", "doc_def_member_collab_label_area": "提案定義（團員／合作／廠牌／地區）",
         "no_area_member_collab_label": "不含地區（團員／合作／廠牌）", "any_relation_incl_cocredit": "任一關係（含共同掛名、廠牌）"}
for k, v in names.items():
    L.append(f"| {v} | {pct(R['coverage_cold_date'][k])} | {pct(R['coverage_cold_strict'][k])} | "
             f"{pct(R['coverage_cold_date_val'][k])} | {pct(R['coverage_cold_strict_val'][k])} |")
lk = R["leakage"]
L += ["", "## 2. 時間洩漏", "",
      f"- 保留的邊中，開始年份晚於 2025 的：{lk['artist_edges_kept_with_begin_after_2025']} 條",
      f"- MusicBrainz 歌手關係有開始日期的比例：{pct(lk['artist_edges_dated'])}",
      f"- 嚴格過濾額外拿掉的歌手關係：{pct(lk['artist_edges_dropped_by_strict'])}；額外拿掉的廠牌邊：{pct(lk['label_edges_dropped_by_strict'])}",
      f"- validation 用的邊中，開始年份在 2025 以後的：{lk['val_artist_edges_kept_with_begin_2025_or_later']} 條",
      f"- validation 截止日（2025-01-01）在 test 的嚴格過濾之外，再拿掉的歌手關係：{pct(lk['artist_edges_dropped_by_val_cut'])}；"
      f"廠牌邊：{pct(lk['label_edges_dropped_by_val_cut'])}", "",
      "## 3. 有路徑的候選比例", "", "每個 split 用自己的截止日（validation 2025-01-01、test 2025-07-01）。", "",
     "| 時間過濾 | validation | test |", "|---|---|---|"]
for mode in ("strict", "date"):
    L.append(f"| {mode} | {pct(R[f'paths_{mode}_val_candidates_with_path'])} | {pct(R[f'paths_{mode}_test_candidates_with_path'])} |")
L += ["", "## 4. validation：答案 vs 錯誤選項（嚴格過濾）", "", "| | 答案 | 錯誤選項 | 倍數 |", "|---|---|---|---|"]
a, w = R["val_paths_strict"][0], R["val_paths_strict"][1]
for k, v in [("any_path", "至少 1 條路徑"), ("via_direct", "1 跳直連"), ("via_artist", "2 跳經過歌手"), ("via_label", "2 跳經過廠牌"),
             ("rel_member_of", "路徑含團員類"), ("rel_collaboration", "路徑含合作類"), ("rel_co_credited", "路徑含共同掛名"),
             ("rel_label", "路徑含廠牌"), ("rel_other", "路徑含其他關係")]:
    L.append(f"| {v} | {pct(a[k])} | {pct(w[k])} | {a[k] / w[k]:.1f}× |" if w[k] else f"| {v} | {pct(a[k])} | {pct(w[k])} | – |")
L += ["", f"只用路徑分數排序（不用 LLM）的 validation 成績：嚴格過濾 HR@10 = {R['val_kg_only_ranker_strict']['HR@10']}、"
      f"NDCG@10 = {R['val_kg_only_ranker_strict']['NDCG@10']}；日期過濾 HR@10 = {R['val_kg_only_ranker_date']['HR@10']}。亂猜是 0.10。"]
open(f"{ROOT}/reports/kg_checks.md", "w", encoding="utf-8").write("\n".join(L) + "\n")
E = ["# 路徑範例（validation，隨機 15 條，嚴格過濾）", "", "| qid | 第幾條 | 類型 | 路徑 |", "|---|---|---|---|"]
E += [f"| {q} | {r} | {v} | {t.replace('|', '/')} |" for q, r, v, t in ex]
open(f"{ROOT}/reports/kg_path_examples.md", "w", encoding="utf-8").write("\n".join(E) + "\n")
print("wrote reports/kg_checks.md, reports/kg_path_examples.md")
