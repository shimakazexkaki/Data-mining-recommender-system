"""The report's case table (Table 6): where each method ranks the answer of a few questions, with the user's top artists,
the answer's 2024 listeners and its links text (the dated evidence).

Ranks come from the committed top-ten files; an answer outside a method's top ten shows as "-" because ranks 11-100 are
not stored for most methods. Exceptions: CF (B4) shows its full rank (common.b4_ranks), and the two KG match versions
show ranks 11-40 from their data/processed/ files (">40" beyond). A method whose prediction file is not there yet (e.g.
the time-valid KG match before its test run) shows "not run". On validation the learned rankers use their cross-validated files (_cv_val), as common.py.
Evidence: the links text of the answer from data/processed/kg_match_dated_<split>.parquet (time-valid KG match's 40 best
candidates) when the answer is there, else from kg_match_<split>.parquet (marked "16-feature file"; same links
wording, its own 40 best), else "-".
Reads data/answer_key/ (an analysis of frozen methods, as slices.py and test_extra.py).
usage, from the repository root:
  python -X utf8 scripts/paper/cases.py                          # the four test questions of the report
  python -X utf8 scripts/paper/cases.py --split val val-00012    # any questions
writes reports/paper/cases_<split>.md
"""
import argparse
import os

import duckdb

from common import ROOT, answers, b4_ranks, questions, read_jsonl, write

CASES = ["test-00801", "test-00492", "test-01511", "test-00223"]
METHODS = [  # report name -> prediction file stem
    ("KG-only", "kg_only"),
    ("KG match t.v.", "kg_match_dated"),
    ("KG match (16)", "kg_match"),
    ("CF (B4)", "b4"),
    ("CF+KG t.v.", "cf_kg_ltr_clean_kg_match_no_undated"),
    ("CF+KG (49)", "cf_kg_ltr_clean_kg_match"),
    ("TransE", "transe"),
    ("KG match+LLM", "match_kgorder_top30_anchor_Llama-3.1-8B-Instruct-fp16"),
    ("CF+KG t.v.+LLM", "clean_kg_match_no_undated_plus_match_kgorder_top30_anchor_Llama-3.1-8B-Instruct-fp16"),
]


def top_ten(stem, split):
    """{qid: top ten} of a prediction file, or None if it is not there"""
    names = ([f"{stem}_cv_val"] if split == "val" else []) + [f"{stem}_{split}"]
    for name in names:
        path = os.path.join(ROOT, "outputs", "predictions", f"{name}.jsonl")
        if os.path.exists(path):
            return {p["qid"]: p["ranking"][:10] for p in read_jsonl(path)}
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("qids", nargs="*")
    args = ap.parse_args()
    qids = args.qids or (CASES if args.split == "test" else [])
    if not qids:
        ap.error("give the question ids (the default four are test questions)")
    qs, ans = questions(args.split), answers(args.split)
    missing = [q for q in qids if q not in qs]
    if missing:
        ap.error(f"not {args.split} questions: {missing}")
    tops = {name: top_ten(stem, args.split) for name, stem in METHODS}

    con = duckdb.connect()
    con.execute("SET enable_progress_bar=false")
    I = f"{ROOT}/data/inputs".replace("\\", "/")
    pop = {a: (n, l) for a, n, l in con.execute(
        f"SELECT artist, name, listeners_2024 FROM read_parquet('{I}/artist_popularity_2024.parquet')").fetchall()}
    users = sorted({int(qs[q]["user_id"]) for q in qids})
    hist = {}
    for u, a, p in con.execute(f"SELECT user_id, artist, plays_2024 FROM read_parquet('{I}/user_history_2024/*.parquet') "
                               f"WHERE user_id IN ({', '.join(map(str, users))}) ORDER BY user_id, plays_2024 DESC, artist").fetchall():
        hist.setdefault(u, []).append((a, p))
    links, deep = {}, {}    # deep[(method, qid)]: rank 11-40 (or ">40") of the two KG match versions
    for stem, name, label in (("kg_match", "KG match (16)", "16-feature file"), ("kg_match_dated", "KG match t.v.", "")):
        path = f"{ROOT}/data/processed/{stem}_{args.split}.parquet".replace("\\", "/")
        if not os.path.exists(path) or tops[name] is None:
            continue
        for q in qids:
            row = con.execute(f"SELECT rank, links FROM read_parquet('{path}') WHERE qid = ? AND candidate = ?",
                              [q, ans[q]["positive"]]).fetchone()
            deep[(name, q)] = str(row[0]) if row and row[0] is not None and row[0] <= 40 else ">40"
            if row and row[0] is not None and row[0] <= 40:   # the dated file comes second, so its text wins
                links[q] = (row[1] or "(no link)") + (f" [{label}]" if label else "")
    cf = b4_ranks(args.split, qs) if tops["CF (B4)"] is not None else {}

    def rank(name, q):
        top = tops[name]
        if top is None:
            return "not run"
        r = top.get(q, [])
        a = ans[q]["positive"]
        if a in r:
            return f"**{r.index(a) + 1}**"
        if name == "CF (B4)":
            return str(cf[q][a])
        return deep.get((name, q), "-")

    lines = [f"# Case table ({args.split}): rank of the answer in each method's top ten (- = outside it; bold = hit)", "",
             "CF (B4): full rank of 100; KG match: ranks up to 40 from data/processed/.", "",
             "| question | user's top artists (2024 plays) | answer (2024 listeners) | " + " | ".join(n for n, _ in METHODS)
             + " | links text of the answer |", "|---|---|---|" + "---|" * len(METHODS) + "---|"]
    for q in qids:
        top3 = ", ".join(f"{pop.get(a, (a, 0))[0]} {p:,}" for a, p in hist.get(int(qs[q]["user_id"]), [])[:3])
        a = ans[q]["positive"]
        name, listeners = pop.get(a, (a, ans[q].get("pos_listeners")))
        lines.append(f"| {q} | {top3} | {name} ({listeners}) | " + " | ".join(rank(n, q) for n, _ in METHODS)
                     + f" | {links.get(q, '-')} |")
    not_run = [n for n, _ in METHODS if tops[n] is None]
    if not_run:
        lines += ["", "not run yet: " + ", ".join(not_run)]
    write(f"cases_{args.split}.md", "\n".join(lines))


if __name__ == "__main__":
    main()
