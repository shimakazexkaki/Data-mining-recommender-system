"""Pool size on validation. Does the order of the methods hold with 20 or 50 candidates per question instead of 100?

Pool P = the answer + the first P-1 negatives of each question (their order is already random). Hit = the answer in the
top P/10, so a random ranking stays at 0.10. Each method's full order of the 100 candidates:
  KG-only    sum of the stored path scores (data/inputs/kg_paths_val.parquet), ties by md5 as in kg_only_rank.py
  KG match   its stored out-of-fold ranks (data/processed/kg_match_val.parquet)
  B4         recomputed with the committed settings (common.b4_ranks)
  CF+KG      out-of-fold scores (common.oof_scores) of clean_kg_match and of the time-valid clean_kg_match_no_undated
Every full order must give the committed top ten. Validation only, so it reads answers_val and nothing of test.
Usage, from the repository root: python -X utf8 scripts/paper/pool.py
Writes reports/paper/pool_val.md
"""
import hashlib

import duckdb

from common import ROOT, answers, b4_ranks, fmt_ci, oof_scores, paired_ci, predictions, questions, write

S = "val"
STEM = {"KG-only": "kg_only", "KG match": "kg_match", "B4": "b4", "CF+KG": "cf_kg_ltr_clean_kg_match",
        "time-valid": "cf_kg_ltr_clean_kg_match_no_undated"}
FEATURES = {"CF+KG": "clean_kg_match", "time-valid": "clean_kg_match_no_undated"}


def tie(c, q):
    return hashlib.md5((c + q).encode()).hexdigest()


def mean(xs):
    return sum(xs) / len(xs)


con = duckdb.connect()
qs, ans = questions(S), answers(S)
qids = sorted(qs)
kgo = {(q, c): s for q, c, s in con.execute(
    f"SELECT qid, candidate, sum(score) FROM read_parquet('{ROOT}/data/inputs/kg_paths_{S}.parquet') GROUP BY 1, 2").fetchall()}
kgm = {(q, c): r for q, c, r in con.execute(
    f"SELECT qid, candidate, rank FROM read_parquet('{ROOT}/data/processed/kg_match_{S}.parquet')").fetchall()}
b4 = b4_ranks(S, qs)
full = {
    "KG-only": {q: sorted(qs[q]["candidates"], key=lambda c: (-kgo.get((q, c), 0.0), tie(c, q))) for q in qids},
    "KG match": {q: sorted(qs[q]["candidates"], key=lambda c: kgm[(q, c)]) for q in qids},
    "B4": {q: sorted(qs[q]["candidates"], key=lambda c: b4[q][c]) for q in qids},
}
for m, features in FEATURES.items():
    sc = oof_scores(features)
    full[m] = {q: sorted(qs[q]["candidates"], key=lambda c: (-sc[(q, c)], tie(c, q))) for q in qids}
for m in full:
    pred = predictions(STEM[m], S)
    bad = sum(full[m][q][:10] != pred[q] for q in qids)
    assert bad == 0, f"{m}: {bad} questions differ from the committed top ten"

cols = ("KG-only", "KG match", "B4", "CF+KG", "time-valid")
lines = ["# Pool size (validation, 3,743 questions, learned rankers out of fold): answer + the first P-1 negatives; "
         "hit = answer in the top P/10", "",
         "| pool | budget | random | " + " | ".join(cols) + " | CF+KG - B4 | time-valid - B4 |",
         "|---|---|---|" + "---|" * len(cols) + "---|---|"]
for P in (20, 50, 100):
    hitsP = {m: [] for m in full}
    for q in qids:
        a = ans[q]["positive"]
        keep = {a} | set([c for c in qs[q]["candidates"] if c != a][:P - 1])
        for m in full:
            sub = [c for c in full[m][q] if c in keep]
            hitsP[m].append(1.0 if a in sub[:P // 10] else 0.0)
    lines.append(f"| {P} | top {P // 10} | 0.100 | " + " | ".join(f"{mean(hitsP[m]):.3f}" for m in cols)
                 + f" | {fmt_ci(*paired_ci(hitsP['CF+KG'], hitsP['B4']))}"
                 + f" | {fmt_ci(*paired_ci(hitsP['time-valid'], hitsP['B4']))} |")
write("pool_val.md", "\n".join(lines))
