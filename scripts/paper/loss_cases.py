"""loss_cases: a case where the time-valid CF+KG loses to CF, and every method's full rank of the case answers (E3, after
the 12/10 reviews). An analysis of frozen methods' test predictions (agreed on 12/09, scripts/paper/README.md).

Reviewer R2 (12/10) asked for a case where the main method and a baseline disagree, with every method's rank. The
report's case table (cases.py) shows ranks 11-100 only for CF and KG match (up to 40); the other methods show "-".
This script scores all 100 candidates of the case questions again with the frozen methods, so every rank is known:
  KG-only        sum of the stored path scores (data/inputs/kg_paths_test.parquet), ties by md5, as kg_only_rank.py
  KG match t.v.  reports/kg_match_dated_model_final.txt on the 6 dated features with the constants of
                 reports/kg_match_dated_settings.json, as kg_match_dated.py
  KG match (16)  reports/kg_match_model_final.txt on the 16 features (kg_match.py's constants), as kg_match.py
  CF (B4)        common.b4_ranks (cached in work/paper_cache/)
  CF+KG t.v.     reports/cf_kg_ltr_clean_kg_match_no_undated_model.txt, as cf_kg_ltr_rank.py (with its checks)
  CF+KG (49)     reports/cf_kg_ltr_clean_kg_match_model.txt, as cf_kg_ltr_rank.py
Check: each method's top ten equals its committed outputs/predictions/<method>_test.jsonl for every question scored here
(otherwise the script stops). TransE and the LLM methods are left out (their scores are not stored).

The loss case is picked by a rule fixed in this code, not by looking at the cases:
  lost = test questions where CF (B4) has the answer in its top ten and the time-valid CF+KG does not (the 87 of Section 7.1)
  pick = among the lost answers without any stored KG path (the most common kind, reason R4), the one CF ranks best;
         ties by question id. The next four in the same order are listed as alternatives, and so is the first lost
         answer that has a path.
For the picked and alternative questions the report lists the candidates that took the answer's place: those in the
time-valid CF+KG's top ten but not in CF's, with the kind of their best stored path and their links text (the dated
evidence, from data/processed/kg_match_dated_test.parquet when they are among KG match's 40 best).
Also: how the 87 lost answers split by path / no path, by CF's rank and by the time-valid CF+KG's rank.
Reads data/answer_key/answers_test.jsonl. Writes reports/paper/loss_cases_test.md (+ .json).
usage, from the repository root: python -X utf8 scripts/paper/loss_cases.py
"""
import gc
import hashlib
import json
import os

import duckdb
import lightgbm as lgb
import numpy as np

from cases import CASES
from common import OUT, ROOT, answers, b4_ranks, predictions, questions, write

import cf_kg_ltr_rank as lr  # noqa: E402  (scripts/ is on the path through common)
import kg_match as km  # noqa: E402
import kg_match_dated as kmd  # noqa: E402

SPLIT = "test"
MAIN, CF = "CF+KG t.v.", "CF (B4)"
METHODS = [("KG-only", "kg_only"), ("KG match t.v.", "kg_match_dated"), ("KG match (16)", "kg_match"), (CF, "b4"),
           (MAIN, "cf_kg_ltr_clean_kg_match_no_undated"), ("CF+KG (49)", "cf_kg_ltr_clean_kg_match")]


def md5(c, qid):
    return hashlib.md5((c + qid).encode()).hexdigest()


def full_order(q, score):
    """candidates by score, ties by md5(candidate || qid) (kg_only_rank.py, kg_match.rank_order, cf_kg_ltr_rank.rank)"""
    return sorted(q["candidates"], key=lambda c: (-score[c], md5(c, q["qid"])))


def booster(path):
    with open(path, encoding="utf-8") as f:     # text mode: git may have changed the line endings
        return lgb.Booster(model_str=f.read())


def main():
    qs, ans = questions(SPLIT), answers(SPLIT)
    tops = {name: predictions(stem, SPLIT) for name, stem in METHODS}
    cf_full = b4_ranks(SPLIT, qs)
    hit = {name: {q: ans[q]["positive"] in tops[name][q] for q in qs} for name, _ in METHODS}
    lost = sorted(q for q in qs if hit[CF][q] and not hit[MAIN][q])

    con = duckdb.connect()
    con.execute("SET enable_progress_bar=false")
    I = f"{ROOT}/data/inputs".replace("\\", "/")
    kind_rows = con.execute(f"SELECT qid, candidate, CASE WHEN bool_or(via = 'direct') THEN '1-hop' WHEN bool_or(via = 'artist') "
                            f"THEN 'via artist' ELSE 'via label' END, sum(score) FROM read_parquet('{I}/kg_paths_{SPLIT}.parquet') "
                            "GROUP BY 1, 2").fetchall()
    kind = {(q, c): k for q, c, k, _ in kind_rows}
    path_sum = {(q, c): s for q, c, _, s in kind_rows}

    def akind(q):
        return kind.get((q, ans[q]["positive"]), "no path")

    no_path = sorted((q for q in lost if akind(q) == "no path"), key=lambda q: (cf_full[q][ans[q]["positive"]], q))
    with_path = sorted((q for q in lost if akind(q) != "no path"), key=lambda q: (cf_full[q][ans[q]["positive"]], q))
    picked = no_path[0] if no_path else with_path[0]
    alternatives = no_path[1:5] + with_path[:1]
    shown = list(dict.fromkeys(CASES + [picked] + alternatives))
    scored = sorted(set(shown) | set(lost))           # every method is scored on these questions
    Q = [qs[q] for q in scored]

    # ---- full scores of every method on Q
    score = {name: {} for name, _ in METHODS}
    for q in Q:
        score["KG-only"][q["qid"]] = {c: path_sum.get((q["qid"], c), 0.0) for c in q["candidates"]}
        score[CF][q["qid"]] = {c: -cf_full[q["qid"]][c] for c in q["candidates"]}
    ctx = lr.Context(ROOT, SPLIT, Q)                  # the CF+KG features (and the 16 KG match features, kg_match.py's constants)
    for name, features in ((MAIN, "clean_kg_match_no_undated"), ("CF+KG (49)", "clean_kg_match")):
        model, cols = lr.load_model(ROOT, features), lr.columns(features)[0]
        for q in Q:
            s = model.predict(ctx.rows(q)[:, cols]) + ctx.init_score(q)
            score[name][q["qid"]] = dict(zip(q["candidates"], s))
    km.load_meta(ROOT)                                # refuses models trained with other features
    m16 = booster(km.model_path(ROOT, "final"))
    for q in Q:
        s = m16.predict(ctx.kg_match[q["qid"]])
        score["KG match (16)"][q["qid"]] = dict(zip(q["candidates"], s))
    del ctx
    gc.collect()
    settings = json.load(open(f"{ROOT}/reports/kg_match_dated_settings.json", encoding="utf-8"))
    if settings["features"] != kmd.DATED:
        raise SystemExit("reports/kg_match_dated_settings.json was made with other features")
    _, _, Xd = kmd.features(SPLIT, Q, settings["setting"])
    S = booster(kmd.model_path("final")).predict(Xd.reshape(-1, Xd.shape[2])).reshape(Xd.shape[:2])
    for k, q in enumerate(Q):
        score["KG match t.v."][q["qid"]] = dict(zip(q["candidates"], S[k]))

    rank = {name: {} for name, _ in METHODS}
    for name, _ in METHODS:
        bad = []
        for q in Q:
            order = full_order(q, score[name][q["qid"]])
            if order[:10] != tops[name][q["qid"]]:
                bad.append(q["qid"])
            rank[name][q["qid"]] = {c: i + 1 for i, c in enumerate(order)}
        if bad:
            raise SystemExit(f"{name}: the rescored top ten differs from the committed file for {len(bad)} questions "
                             f"(first {bad[0]}): nothing written")
    checks = f"Check: every method's rescored top ten equals its committed test file for all {len(Q)} questions scored here."
    print(checks, flush=True)

    # ---- names, histories, links texts
    pop = {a: (n, l) for a, n, l in con.execute(
        f"SELECT artist, name, listeners_2024 FROM read_parquet('{I}/artist_popularity_2024.parquet')").fetchall()}
    users = sorted({int(qs[q]["user_id"]) for q in shown})
    hist = {}
    for u, a, p in con.execute(f"SELECT user_id, artist, plays_2024 FROM read_parquet('{I}/user_history_2024/*.parquet') "
                               f"WHERE user_id IN ({', '.join(map(str, users))}) ORDER BY user_id, plays_2024 DESC, artist").fetchall():
        hist.setdefault(u, []).append((a, p))
    links = {}
    dated = f"{ROOT}/data/processed/kg_match_dated_{SPLIT}.parquet".replace("\\", "/")
    if os.path.exists(dated):
        links = {(q, c): t for q, c, t in con.execute(f"SELECT qid, candidate, links FROM read_parquet('{dated}')").fetchall()}

    def name(a):
        return pop.get(a, (a, None))[0]

    def cell(n, q):
        r = rank[n][q][ans[q]["positive"]]
        return f"**{r}**" if r <= 10 else str(r)

    def row(q, note=""):
        a = ans[q]["positive"]
        top3 = ", ".join(f"{name(x)} {p:,}" for x, p in hist.get(int(qs[q]["user_id"]), [])[:3])
        return (f"| {q}{note} | {top3} | {name(a)} ({ans[q]['pos_listeners']}; {akind(q)}) | "
                + " | ".join(cell(n, q) for n, _ in METHODS) + " |")

    head = ("| question | user's top artists (2024 plays) | answer (listeners; best path) | " + " | ".join(n for n, _ in METHODS)
            + " |", "|---|---|---|" + "---|" * len(METHODS))
    L = [f"# Every method's full rank of the answer, and a case the time-valid CF+KG loses ({SPLIT}, E3)", "",
         "Rank of the answer among the 100 candidates (bold = in the top ten). Every method's scores were recomputed for "
         "these questions with its frozen model.", "", checks, "", "## The report's four cases and the picked loss case", "",
         *head]
    for q in CASES:
        L.append(row(q))
    L.append(row(picked, " (picked)"))

    # ---- the 87 lost answers
    def bucket(r, cuts):
        for lo, hi in cuts:
            if lo <= r <= hi:
                return f"{lo}-{hi}"
    cf_b = [bucket(cf_full[q][ans[q]["positive"]], [(1, 3), (4, 7), (8, 10)]) for q in lost]
    mn_r = [rank[MAIN][q][ans[q]["positive"]] for q in lost]
    mn_b = [bucket(r, [(11, 20), (21, 50), (51, 100)]) for r in mn_r]
    kinds = [akind(q) for q in lost]
    L += ["", f"## The {len(lost)} answers CF has in its top ten and the time-valid CF+KG does not", "",
          "| | " + " | ".join(["no path", "via label", "via artist", "1-hop"]) + " |", "|---|---|---|---|---|",
          "| answer's best path | " + " | ".join(str(kinds.count(k)) for k in ["no path", "via label", "via artist", "1-hop"]) + " |", "",
          "| CF's rank | 1-3 | 4-7 | 8-10 |", "|---|---|---|---|",
          "| answers | " + " | ".join(str(cf_b.count(b)) for b in ["1-3", "4-7", "8-10"]) + " |", "",
          "| time-valid CF+KG's rank | 11-20 | 21-50 | 51-100 | median |", "|---|---|---|---|---|",
          "| answers | " + " | ".join(str(mn_b.count(b)) for b in ["11-20", "21-50", "51-100"]) + f" | {int(np.median(mn_r))} |", "",
          "## The picked case and the alternatives", "",
          "Rule (fixed in the code): among the lost answers without a stored KG path, the one CF ranks best (ties: question "
          "id); then the next four, and the first lost answer with a path.", "", *head]
    for q in [picked] + alternatives:
        L.append(row(q, " (picked)" if q == picked else (" (with a path)" if akind(q) != "no path" else "")))
    L += ["", "Candidates that took the answer's place: in the time-valid CF+KG's top ten but not in CF's "
          "(rank under CF+KG t.v. / CF; best stored path; links text when among KG match t.v.'s 40 best):", ""]
    out_cases = {}
    for q in [picked] + alternatives:
        new = [c for c in tops[MAIN][q] if c not in tops[CF][q]]
        L.append(f"- {q} ({name(ans[q]['positive'])}): " + "; ".join(
            f"{name(c)} ({rank[MAIN][q][c]} / {cf_full[q][c]}; {kind.get((q, c), 'no path')}; "
            f"{links.get((q, c)) or '-'})" for c in new))
        out_cases[q] = {"answer": name(ans[q]["positive"]), "answer_path": akind(q),
                        "ranks": {n: rank[n][q][ans[q]["positive"]] for n, _ in METHODS},
                        "took_its_place": [{"candidate": name(c), "rank_main": rank[MAIN][q][c], "rank_cf": cf_full[q][c],
                                            "path": kind.get((q, c), "no path"), "links": links.get((q, c))} for c in new]}
    write(f"loss_cases_{SPLIT}.md", "\n".join(L))
    data = {"picked": picked, "alternatives": alternatives, "lost": len(lost),
            "lost_by_path": {k: kinds.count(k) for k in ["no path", "via label", "via artist", "1-hop"]},
            "lost_cf_rank": {b: cf_b.count(b) for b in ["1-3", "4-7", "8-10"]},
            "lost_main_rank": {b: mn_b.count(b) for b in ["11-20", "21-50", "51-100"]}, "lost_main_rank_median": float(np.median(mn_r)),
            "full_ranks": {q: {n: rank[n][q][ans[q]["positive"]] for n, _ in METHODS} for q in shown}, "cases": out_cases}
    with open(os.path.join(OUT, f"loss_cases_{SPLIT}.json"), "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
