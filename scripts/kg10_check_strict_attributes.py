"""kg10: does the strict time filter remove attributes more often from answers than from wrong options? (validation only)

Why: kg09 drops an artist's type, area and year if the artist row was edited after the cut, and a genre if its votes
changed after the cut. Artists that people start playing in 2025 may also be edited more in 2025, so answers could lose
more attributes than wrong options. A learned model (KG match, CF+KG) can then read "missing" as a hint that a candidate
is the answer; README section 7, known issue 8 found this for label edges (15.4% of answers vs 9.7% of wrong options
lost all of them). The wrong options of a question have exactly as many 2024 listeners as its answer, so popularity does
not explain a difference.
What is compared, answers vs wrong options, over the 3,743 validation questions:
  1. the candidate's own type, area, begin_year, genres: share with a value in the old file, share with a value after
     the strict filter, and among those with an old value, share removed. Paired per question: the answer minus the
     mean of its 99 wrong options, with a 95% bootstrap CI over questions (2,000 resamples, seed 2026).
  2. how the presence gap (answer minus wrong options) changes from the old file to the strict file. A negative change
     means the strict filter makes "missing" point towards the answer.
  3. the candidate's KG neighbours (artist-artist edges kept on validation): share of their genres / area / year values
     removed. KG match also uses these (its nb features); label mates are not checked here.
Reads data/answer_key: this is a check, not a method. Test answers are not read.
usage: python kg10_check_strict_attributes.py <root>
outputs: reports/strict_attributes_check_val.md / .json
"""
import json, sys
import duckdb
import numpy as np

ROOT = sys.argv[1].replace("\\", "/")
INP, KEY, KG = f"{ROOT}/data/inputs", f"{ROOT}/data/answer_key", f"{ROOT}/data/inputs/kg"
ATTRS = ["type", "area", "begin_year", "genres"]
NAME = {"type": "類型", "area": "地區", "begin_year": "出生／成立年", "genres": "genres", "any": "四種裡至少一種"}
B, SEED = 2000, 2026
con = duckdb.connect()
con.execute("SET enable_progress_bar=false; SET memory_limit='5GB'; SET threads=2")
con.execute(f"""CREATE TABLE c AS
SELECT q.qid, q.i, q.cand, (q.cand = k.positive) AS is_ans
FROM (SELECT qid, unnest(candidates) AS cand, generate_subscripts(candidates, 1) AS i
      FROM read_json_auto('{INP}/questions_val.jsonl')) q
JOIN read_json_auto('{KEY}/answers_val.jsonl') k USING (qid)""")
nq, n_ans = con.execute("SELECT count(DISTINCT qid), sum(is_ans::INT) FROM c").fetchone()
assert nq == n_ans, "every question needs exactly one answer among its candidates"
old_has = {a: f"o.{a} IS NOT NULL" for a in ATTRS}
new_has = {a: f"s.{a}_val IS NOT NULL" for a in ATTRS}
old_has["any"] = "(" + " OR ".join(old_has[a] for a in ATTRS) + ")"
new_has["any"] = "(" + " OR ".join(new_has[a] for a in ATTRS) + ")"
cols = ", ".join([f"({old_has[a]})::INT AS old_{a}, ({new_has[a]})::INT AS new_{a}" for a in old_has] +
                 ["coalesce(s.in_mb AND NOT s.row_ok_val, false)::INT AS edited",
                  "coalesce(s.in_mb, false)::INT AS in_mb",
                  # share of the old top-5 genres still among the strict top 5 (-1 = no old genres)
                  """CASE WHEN o.genres IS NOT NULL THEN len(list_intersect(string_split(o.genres, '|'),
                         string_split(coalesce(s.genres_val, ''), '|'))) / len(string_split(o.genres, '|'))
                         ELSE -1.0 END AS genre_kept"""])
# numpy only (no pandas); every column is non-NULL so the arrays are plain
df = con.execute(f"""SELECT c.is_ans::INT AS is_ans, {cols}
FROM c LEFT JOIN read_parquet('{KG}/artist_attributes.parquet') o ON o.artist = c.cand
LEFT JOIN read_parquet('{KG}/artist_attributes_strict.parquet') s ON s.artist = c.cand
ORDER BY c.qid, c.i""").fetchnumpy()
Q = int(nq)
assert len(df["is_ans"]) == Q * 100, "expected 100 candidates per question"
grid = lambda col: np.asarray(df[col], dtype=float).reshape(Q, 100)
ans = grid("is_ans").astype(bool)
rng = np.random.default_rng(SEED)
boot_idx = rng.integers(0, Q, size=(B, Q))


def paired(x, valid):
    """x, valid: (Q, 100). Per question: answer's x minus the mean x of its valid wrong options; questions where the
    answer or all wrong options are invalid are skipped. -> answer mean, wrong-option mean, diff, CI, n questions"""
    a = np.where(ans, x, 0).sum(axis=1)
    a[~(ans & valid).any(axis=1)] = np.nan
    w = ~ans & valid
    with np.errstate(invalid="ignore", divide="ignore"):
        n = np.where(w, x, 0).sum(axis=1) / w.sum(axis=1)
    keep = ~np.isnan(a) & ~np.isnan(n)
    d = a - n   # NaN where the question is skipped
    d_b = np.array([np.nanmean(d[ix]) for ix in boot_idx])
    return dict(answer=float(np.mean(a[keep])), wrong=float(np.mean(n[keep])), diff=float(np.mean(d[keep])),
                ci=[float(np.percentile(d_b, 2.5)), float(np.percentile(d_b, 97.5))], n_questions=int(keep.sum()))


everyone = np.ones((Q, 100), bool)
R = {"questions": int(Q), "own": {}, "gap_change": {}}
for a in ATTRS + ["any"]:
    o, s = grid(f"old_{a}"), grid(f"new_{a}")
    R["own"][a] = {"old_present": paired(o, everyone), "strict_present": paired(s, everyone),
                   "removed_if_old": paired(o * (1 - s), o == 1)}
    gap_old = np.where(ans, o, 0).sum(1) - np.where(~ans, o, 0).sum(1) / 99
    gap_new = np.where(ans, s, 0).sum(1) - np.where(~ans, s, 0).sum(1) / 99
    ch = gap_new - gap_old
    ch_b = np.array([ch[ix].mean() for ix in boot_idx])
    R["gap_change"][a] = dict(change=float(ch.mean()), ci=[float(np.percentile(ch_b, 2.5)), float(np.percentile(ch_b, 97.5))])
R["edited_after_cut"] = paired(grid("edited"), grid("in_mb") == 1)
gk = grid("genre_kept")
gk[gk < 0] = np.nan
R["genre_share_kept"] = paired(np.nan_to_num(gk), ~np.isnan(gk))

# 3. KG neighbours (artist-artist edges kept on validation)
con.execute(f"""CREATE TABLE nb AS
SELECT DISTINCT c.qid, c.i, e.dst AS nb FROM c JOIN read_parquet('{KG}/edges_artist/*.parquet') e
ON e.src = c.cand WHERE e.ok_strict_val""")
nb_cols = ", ".join(f"coalesce(avg(CASE WHEN o.{a} IS NOT NULL THEN (s.{a}_val IS NULL)::INT END), -1.0) AS rm_{a}"
                    for a in ("genres", "area", "begin_year"))   # -1 = no neighbour with an old value
nbdf = con.execute(f"""SELECT {nb_cols}
FROM c LEFT JOIN nb USING (qid, i) LEFT JOIN read_parquet('{KG}/artist_attributes.parquet') o ON o.artist = nb.nb
LEFT JOIN read_parquet('{KG}/artist_attributes_strict.parquet') s ON s.artist = nb.nb
GROUP BY c.qid, c.i ORDER BY c.qid, c.i""").fetchnumpy()
assert len(nbdf["rm_genres"]) == Q * 100
R["neighbours_removed"] = {}
for a in ("genres", "area", "begin_year"):
    x = np.asarray(nbdf[f"rm_{a}"], dtype=float).reshape(Q, 100)
    x[x < 0] = np.nan
    R["neighbours_removed"][a] = paired(np.nan_to_num(x), ~np.isnan(x))

with open(f"{ROOT}/reports/strict_attributes_check_val.json", "w", encoding="utf-8") as f:
    json.dump(R, f, indent=2, ensure_ascii=False)

pct = lambda v: f"{100 * v:.1f}%"
pp = lambda v: f"{100 * v:+.1f}"
ci = lambda c: f"[{100 * c[0]:+.1f}, {100 * c[1]:+.1f}]"
sig = lambda c: c[0] > 0 or c[1] < 0
L = ["# 嚴格時間過濾的屬性：答案和錯誤選項被刪的比例", "",
     "由 `scripts/kg10_check_strict_attributes.py` 產生。只用 validation 的 "
     f"{Q:,} 題；屬性用 validation 的截止日（2025-01-01）。同一題的錯誤選項和答案的 2024 聽眾數相同。",
     "差值是每題「答案 − 99 個錯誤選項的平均」再對題目平均，單位是百分點，95% CI 用題目做 bootstrap（2,000 次）。", "",
     "## 1. 候選自己的屬性", "",
     "| 屬性 | 舊檔有值：答案／錯誤選項 | 嚴格版有值：答案／錯誤選項 | 舊檔有值的人被刪：答案／錯誤選項 | 被刪的差（95% CI） | 比值 |",
     "|---|---|---|---|---|---|"]
for a in ATTRS + ["any"]:
    r = R["own"][a]
    o, s, m = r["old_present"], r["strict_present"], r["removed_if_old"]
    ratio = m["answer"] / m["wrong"] if m["wrong"] > 0 else float("nan")
    L.append(f"| {NAME[a]} | {pct(o['answer'])}／{pct(o['wrong'])} | {pct(s['answer'])}／{pct(s['wrong'])} | "
             f"{pct(m['answer'])}／{pct(m['wrong'])} | {pp(m['diff'])} {ci(m['ci'])}{' *' if sig(m['ci']) else ''} | {ratio:.2f}× |")
e, g = R["edited_after_cut"], R["genre_share_kept"]
L += ["", f"- 歌手資料在截止日以後被編輯過（類型、地區、年份會一起被刪）：答案 {pct(e['answer'])}、錯誤選項 {pct(e['wrong'])}，"
          f"差 {pp(e['diff'])} {ci(e['ci'])}。",
      f"- 舊檔有 genres 的候選，舊的前 5 個 genres 還留在嚴格版前 5 個裡的比例：答案 {pct(g['answer'])}、錯誤選項 {pct(g['wrong'])}，"
      f"差 {pp(g['diff'])} {ci(g['ci'])}。", "",
      "## 2. 「有沒有值」這個訊號的變化", "",
      "有值比例的差（答案 − 錯誤選項），嚴格版減舊檔。負的代表嚴格過濾讓「沒有值」更像答案。", "",
      "| 屬性 | 變化（百分點，95% CI） |", "|---|---|"]
for a in ATTRS + ["any"]:
    r = R["gap_change"][a]
    L.append(f"| {NAME[a]} | {pp(r['change'])} {ci(r['ci'])}{' *' if sig(r['ci']) else ''} |")
L += ["", "## 3. 候選的 KG 鄰居", "",
      "validation 保留的歌手－歌手邊連到的歌手，舊檔有值的屬性被刪的比例（每位候選先對鄰居平均）。KG match 的 nb 特徵用到這些；廠牌夥伴沒有檢查。", "",
      "| 屬性 | 答案／錯誤選項 | 差（95% CI） |", "|---|---|---|"]
for a in ("genres", "area", "begin_year"):
    r = R["neighbours_removed"][a]
    L.append(f"| {NAME[a]} | {pct(r['answer'])}／{pct(r['wrong'])} | {pp(r['diff'])} {ci(r['ci'])}{' *' if sig(r['ci']) else ''} |")
L += ["", "`*`：95% CI 不含 0。對照：邊的嚴格過濾讓 15.4% 的答案、9.7% 的錯誤選項失去所有廠牌關係（比值約 1.6×，README 第 7 節已知問題 8）。", ""]
with open(f"{ROOT}/reports/strict_attributes_check_val.md", "w", encoding="utf-8") as f:
    f.write("\n".join(L))
print("\n".join(L))
