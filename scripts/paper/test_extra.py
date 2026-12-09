"""Post-test analyses of the frozen methods for the report revision. Reads data/answer_key/ (both splits).

The team allowed reading the test answers for these analyses on 2026-12-09.
No method, feature or setting changes because of them. The main result is the time-valid CF+KG
(clean_kg_match_no_undated); "full" is clean_kg_match, the sensitivity version with undated facts.
0. ablation  time-valid - clean (the six dated KG match features) on test, with the paired bootstrap of eval_subset.py.
             Comparisons already in reports/ are recomputed to check that the bootstrap matches them.
1. reasons   which KG reason the answer carries, for each CF+KG version's hits and the answers it gains and loses
             against B4 (Table 8 on test); and how often each method rescues the answers B4 ranks 11-100
2. cohort    test restricted to users who listened in 2025H1, i.e. a cohort known before the test period starts
3. val->test the same users in both splits; answer popularity; and how much of each user's 2025H1 listening was new
Usage, from the repository root: python -X utf8 scripts/paper/test_extra.py
Writes reports/paper/test_extra.md
"""
import re

import duckdb

from common import ROOT, answers, b4_ranks, fmt_ci, hits, ndcg, paired_ci, predictions, questions, write

METHODS = {"KG-only": "kg_only", "KG match": "kg_match", "B4": "b4", "clean": "cf_kg_ltr_clean",
           "time-valid": "cf_kg_ltr_clean_kg_match_no_undated", "full": "cf_kg_ltr_clean_kg_match"}
COLS = ("KG-only", "KG match", "B4", "time-valid", "full")
RATIO = re.compile(r"\(x([\d.]+)\)")
con = duckdb.connect()
Q = {s: questions(s) for s in ("val", "test")}
A = {s: answers(s) for s in ("val", "test")}
P = {s: {m: predictions(stem, s) for m, stem in METHODS.items()} for s in ("val", "test")}
H = {s: {m: dict(zip(sorted(Q[s]), hits(P[s][m], A[s], sorted(Q[s])))) for m in METHODS} for s in ("val", "test")}
qids = sorted(Q["test"])
lines = ["# Post-test analyses (frozen methods; reads the answer keys)", ""]


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def hr_row(split, sel, cols=COLS):
    return " | ".join(f"{mean([H[split][m][q] for q in sel]):.3f}" for m in cols)


def gaps(split, sel):
    return " | ".join(fmt_ci(*paired_ci([H[split][m][q] for q in sel], [H[split]["B4"][q] for q in sel]))
                      for m in ("time-valid", "full"))


# ---------------------------------------------------------------- 0. paired comparisons on test
N = {m: dict(zip(qids, ndcg(P["test"][m], A["test"], qids))) for m in ("B4", "clean", "time-valid", "full")}
lines += ["## 0. Paired comparisons on test (2,000 resamples of questions, seed 2026, as eval_subset.py)", "",
          "| comparison | HR@10 difference [95% CI] | NDCG@10 difference [95% CI] | only this hits / only the other | reports/ says |",
          "|---|---|---|---|---|"]
for a, b, ref in (("time-valid", "B4", "+0.025 [0.016, 0.035], 179/87"), ("full", "time-valid", "+0.014 [0.006, 0.022], 145/95"),
                  ("full", "clean", "+0.023 [0.014, 0.032], 192/108"), ("time-valid", "clean", "(not compared before)")):
    hx, hy = [H["test"][a][q] for q in qids], [H["test"][b][q] for q in qids]
    nx, ny = [N[a][q] for q in qids], [N[b][q] for q in qids]
    only = f"{sum(x > y for x, y in zip(hx, hy))} / {sum(x < y for x, y in zip(hx, hy))}"
    lines.append(f"| {a} - {b} | {fmt_ci(*paired_ci(hx, hy))} | {fmt_ci(*paired_ci(nx, ny))} | {only} | {ref} |")

# ---------------------------------------------------------------- 1. reasons (test)
ev = {(q, c): (own, links, around) for q, c, own, links, around in con.execute(
    f"SELECT qid, candidate, own, links, around FROM read_parquet('{ROOT}/data/processed/kg_match_test.parquet') "
    "WHERE own IS NOT NULL").fetchall()}
path = {r[0] for r in con.execute(
    f"SELECT DISTINCT qid || '|' || candidate FROM read_parquet('{ROOT}/data/inputs/kg_paths_test.parquet')").fetchall()}


def reason(q):
    a = A["test"][q]["positive"]
    own, links, around = ev.get((q, a), (None, None, None))
    fact = any(float(x) >= 1.5 for t in (own, around) for x in RATIO.findall(t or ""))
    return f"{q}|{a}" in path, bool(links), fact, (q, a) in ev


groups = {}
for m in ("time-valid", "full"):
    groups[f"{m} hits"] = [q for q in qids if H["test"][m][q]]
    groups[f"{m} gained vs B4"] = [q for q in qids if H["test"][m][q] and not H["test"]["B4"][q]]
    groups[f"{m} lost vs B4"] = [q for q in qids if H["test"]["B4"][q] and not H["test"][m][q]]
groups["B4 hits"] = [q for q in qids if H["test"]["B4"][q]]
groups["all test answers"] = qids
lines += ["", "## 1. Which KG reason the answer carries (test)", "",
          "path = a stored KG path (Section 4.1); link = the evidence text names a KG link to an artist the user played; "
          "fact = the text shows a genre or area at least 1.5x over-represented in the user's profile. "
          "Paths and links use the test-cut KG (dated); facts are undated. A text exists only for KG match's 40 best candidates.", "",
          "| group | n | path | link | path or link (dated) | fact only | any reason | none | no text |",
          "|---|---|---|---|---|---|---|---|---|"]
for name, sel in groups.items():
    r = [reason(q) for q in sel]
    n = len(r)
    dated = sum(x[0] or x[1] for x in r)
    anyr = sum(x[0] or x[1] or x[2] for x in r)
    pct = lambda k: f"{k} ({100 * k / n:.1f}%)"
    lines.append(f"| {name} | {n} | {pct(sum(x[0] for x in r))} | {pct(sum(x[1] for x in r))} | {pct(dated)} | "
                 f"{pct(sum((not (x[0] or x[1])) and x[2] for x in r))} | {pct(anyr)} | {pct(n - anyr)} | {pct(sum(not x[3] for x in r))} |")

# rescue rates with intervals (one-sample bootstrap = paired_ci against zeros)
b4_rank = b4_ranks("test", Q["test"])
lines += ["", "Share of the answers B4 ranks outside its top ten that each method puts in its top ten (95% interval):", "",
          "| B4 rank | n | KG match | time-valid | full |", "|---|---|---|---|---|"]
for lo, hi in ((11, 20), (21, 50), (51, 100)):
    sel = [q for q in qids if lo <= b4_rank[q][A["test"][q]["positive"]] <= hi]
    cells = [fmt_ci(*paired_ci([H["test"][m][q] for q in sel], [0.0] * len(sel))).replace("+", "")
             for m in ("KG match", "time-valid", "full")]
    lines.append(f"| {lo}-{hi} | {len(sel)} | " + " | ".join(cells) + " |")

# ---------------------------------------------------------------- 2. cohort known before the test period
periods = f"read_parquet('{ROOT}/data/answer_key/user_artist_periods/*.parquet')"
act = dict(con.execute(f"SELECT user_id, sum(plays_2025h1 + feat_2025h1) FROM {periods} GROUP BY 1").fetchall())
sel = [q for q in qids if act.get(Q["test"][q]["user_id"], 0) > 0]
rest = [q for q in qids if act.get(Q["test"][q]["user_id"], 0) == 0]
lines += ["", "## 2. Test users already active before the test period (any listen in 2025H1)", "",
          "| test subset | n | KG-only | KG match | B4 | time-valid | full | time-valid - B4 | full - B4 |",
          "|---|---|---|---|---|---|---|---|---|",
          f"| all | {len(qids):,} | {hr_row('test', qids)} | {gaps('test', qids)} |",
          f"| listened in 2025H1 | {len(sel):,} | {hr_row('test', sel)} | {gaps('test', sel)} |"]
if rest:
    lines.append(f"| no listen in 2025H1 | {len(rest):,} | {hr_row('test', rest)} | {gaps('test', rest)} |")

# ---------------------------------------------------------------- 3. val -> test
uv = {Q["val"][q]["user_id"]: q for q in Q["val"]}
ut = {Q["test"][q]["user_id"]: q for q in Q["test"]}
both = sorted(set(uv) & set(ut))
lines += ["", "## 3. Validation to test", "",
          "Validation numbers of the learned rankers are cross-validated (each question scored by a model that never saw it).", "",
          "| questions | n | KG-only | KG match | B4 | time-valid | full |", "|---|---|---|---|---|---|---|",
          f"| val, all | {len(Q['val']):,} | {hr_row('val', sorted(Q['val']))} |",
          f"| test, all | {len(qids):,} | {hr_row('test', qids)} |",
          f"| val, users in both splits | {len(both):,} | {hr_row('val', [uv[u] for u in both])} |",
          f"| test, same users | {len(both):,} | {hr_row('test', [ut[u] for u in both])} |"]
for s in ("val", "test"):
    ls = [A[s][q]["pos_listeners"] for q in Q[s]]
    lines.append(f"\n{s}: answer listeners mean {mean(ls):.2f}, share with 3-4 listeners {mean([x <= 4 for x in ls]):.3f}")
lines += ["", "B4 by answer popularity, val vs test:", "", "| answer listeners | val n | val B4 | test n | test B4 |", "|---|---|---|---|---|"]
for lo, hi in ((3, 4), (5, 9), (10, 22)):
    sv = [q for q in Q["val"] if lo <= A["val"][q]["pos_listeners"] <= hi]
    st = [q for q in qids if lo <= A["test"][q]["pos_listeners"] <= hi]
    lines.append(f"| {lo}-{hi} | {len(sv)} | {mean([H['val']['B4'][q] for q in sv]):.3f} | {len(st)} | {mean([H['test']['B4'][q] for q in st]):.3f} |")

# how much of each user's 2025H1 listening went to artists outside the history both splits use
# (plays from 2023-02-16 to the end of 2024): taste drift between the history and the test period
drift = dict(con.execute(f"""SELECT user_id, sum(CASE WHEN plays_lookback + plays_2024 = 0 THEN plays_2025h1 ELSE 0 END)::DOUBLE
                             / nullif(sum(plays_2025h1), 0) FROM {periods} GROUP BY 1""").fetchall())
users = [u for u in both if drift.get(u) is not None]
srt = sorted(drift[u] for u in users)
cuts = (srt[len(srt) // 3], srt[2 * len(srt) // 3])
lines += ["", f"Users in both splits by the share of their 2025H1 plays on artists they did not play before 2025 "
              f"(tertile cuts {cuts[0]:.2f}, {cuts[1]:.2f}). A larger share = a taste that moved more before the test period:", "",
          "| 2025H1 new-artist share | n | split | KG-only | KG match | B4 | time-valid | full |", "|---|---|---|---|---|---|---|---|"]
for name, f in (("low", lambda x: x < cuts[0]), ("middle", lambda x: cuts[0] <= x < cuts[1]), ("high", lambda x: x >= cuts[1])):
    us = [u for u in users if f(drift[u])]
    lines.append(f"| {name} | {len(us)} | val | {hr_row('val', [uv[u] for u in us])} |")
    lines.append(f"| {name} | {len(us)} | test | {hr_row('test', [ut[u] for u in us])} |")
share = {s: con.execute(f"""SELECT sum(CASE WHEN plays_lookback + plays_2024 > 0 THEN plays_{p} ELSE 0 END)::DOUBLE / sum(plays_{p})
                            FROM {periods} WHERE user_id IN ({",".join(map(str, both))})""").fetchone()[0]
         for s, p in (("2025H1", "2025h1"), ("2025H2", "2025h2"))}
lines.append(f"\nSame users: share of period plays that go to artists played before 2025: 2025H1 {share['2025H1']:.3f}, 2025H2 {share['2025H2']:.3f}")

write("test_extra.md", "\n".join(lines))
