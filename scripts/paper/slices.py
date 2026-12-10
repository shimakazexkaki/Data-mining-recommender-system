"""Table 6 of the report, recomputed, with a paired-bootstrap 95% interval for every slice.

Slices (answer = the hidden artist of a question):
  evidence   the strongest kind among the answer's stored KG paths (kg_paths_<split>): 1-hop > via artist > via label, or none
  listeners  the answer's 2024 listeners among the 5,000 users: 3-4, 5-9, 10-22
  B4 rank    the answer's rank under B4 among the 100 candidates: 11-20, 21-50, 51-100
  users      light / heavy = lowest / highest third of questions by the user's artists with >= 5 plays in 2024
Methods: the committed ones of common.PRED, plus the time-valid KG match (README 3.7, kg_match_dated_<split>.jsonl) when
its file is there: on validation its out-of-fold file, on test the registered run. Without the file the column is left
out (and the script says so).
Usage, from the repository root: python -X utf8 scripts/paper/slices.py test   (or val; val uses the cross-validated rankers)
Writes reports/paper/slices_<split>.md. B4's ranks of all candidates are cached in work/paper_cache/.
"""
import sys

import duckdb

from common import PRED, ROOT, answers, b4_ranks, fmt_ci, hits, paired_ci, predictions, questions, write

split = sys.argv[1] if len(sys.argv) > 1 else "test"

qs, ans = questions(split), answers(split)
qids = sorted(qs)
preds = {m: predictions(stem, split) for m, stem in PRED.items()}
OPTIONAL = {"KG match t.v.": "kg_match_dated"}   # time-valid KG match: only once its file exists
for m, stem in OPTIONAL.items():
    try:
        preds[m] = predictions(stem, split)
    except FileNotFoundError:
        print(f"outputs/predictions/{stem}_{split}.jsonl is not there yet: column '{m}' left out", flush=True)
        continue
    assert set(preds[m]) == set(qids), f"{stem}_{split}.jsonl does not cover the {len(qids)} {split} questions"
H = {m: dict(zip(qids, hits(p, ans, qids))) for m, p in preds.items()}

b4_rank = b4_ranks(split, qs)

con = duckdb.connect()
# the strongest kind among the answer's stored paths: 1-hop > via an artist > via a label
best = dict(con.execute(f"SELECT qid || '|' || candidate, CASE WHEN bool_or(via = 'direct') THEN 'direct' "
                        "WHEN bool_or(via = 'artist') THEN 'artist' ELSE 'label' END "
                        f"FROM read_parquet('{ROOT}/data/inputs/kg_paths_{split}.parquet') GROUP BY 1").fetchall())
liked = dict(con.execute(f"SELECT user_id, count(*) FROM read_parquet('{ROOT}/data/inputs/user_history_2024/*.parquet') "
                         "WHERE plays_2024 >= 5 GROUP BY 1").fetchall())
n_liked = {q: liked.get(qs[q]["user_id"], 0) for q in qids}
srt = sorted(n_liked.values())
lo_cut, hi_cut = srt[len(srt) // 3], srt[(2 * len(srt)) // 3]


def via(q):
    return best.get(f"{q}|{ans[q]['positive']}")


def b4r(q):
    return b4_rank[q][ans[q]["positive"]]


slices = [
    ("all questions", lambda q: True),
    ("answer has a path", lambda q: via(q) is not None),
    ("best: 1-hop", lambda q: via(q) == "direct"),
    ("best: via artist", lambda q: via(q) == "artist"),
    ("best: via label", lambda q: via(q) == "label"),
    ("no path", lambda q: via(q) is None),
    ("3-4 listeners", lambda q: ans[q]["pos_listeners"] <= 4),
    ("5-9 listeners", lambda q: 5 <= ans[q]["pos_listeners"] <= 9),
    ("10-22 listeners", lambda q: ans[q]["pos_listeners"] >= 10),
    ("B4 rank 11-20", lambda q: 11 <= b4r(q) <= 20),
    ("B4 rank 21-50", lambda q: 21 <= b4r(q) <= 50),
    ("B4 rank 51-100", lambda q: b4r(q) >= 51),
    (f"light users (< {lo_cut} liked)", lambda q: n_liked[q] < lo_cut),
    (f"heavy users (>= {hi_cut} liked)", lambda q: n_liked[q] >= hi_cut),
]

cols = ["KG-only"] + [m for m in OPTIONAL if m in preds] + ["KG match", "B4", "CF+KG", "CF+KG no undated"]
lines = [f"# Slices of {split}, HR@10, with paired 95% intervals of the gap to B4", "",
         "| slice | n | " + " | ".join(cols) + " | CF+KG - B4 | no undated - B4 |",
         "|---|---|" + "---|" * len(cols) + "---|---|"]
for name, f in slices:
    sel = [q for q in qids if f(q)]
    row = [f"{sum(H[m][q] for q in sel) / len(sel):.3f}" for m in cols]
    g1 = paired_ci([H["CF+KG"][q] for q in sel], [H["B4"][q] for q in sel])
    g2 = paired_ci([H["CF+KG no undated"][q] for q in sel], [H["B4"][q] for q in sel])
    lines.append(f"| {name} | {len(sel):,} | " + " | ".join(row) + f" | {fmt_ci(*g1)} | {fmt_ci(*g2)} |")
write(f"slices_{split}.md", "\n".join(lines))
