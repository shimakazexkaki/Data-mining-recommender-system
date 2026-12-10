"""dated_evidence: evidence texts with time stamps only, for the time-valid CF+KG's top ten (the report's main result).

Why: the time-valid CF+KG ranks without genres, area, era or type, but the texts shown with it so far came from KG
match (own facts, neighbourhood, links), and the first two use exactly those undated attributes (faithfulness_test.md:
"no: 2026 dump attributes"). Here every item of its top ten gets only the links text (kg_match.links_text, the same
function KG match uses): the candidate's edges in the split's time-cut KG to artists the user played in 2024, with the
play counts. Every item gets a text when it has a link, not only KG match's 40 best candidates.
Method side: reads no answers except for the one coverage line on hits (skipped with --check or --no-answers; the team
agreed on 12/09 to read test answers for analyses of frozen methods).

  1. the texts                  data/processed/cf_kg_dated_evidence_<split>.parquet (qid, candidate, cf_kg_rank, links)
  2. a consistency check        for items that KG match also explained, the text must equal its links column
  3. coverage                   items of the top ten with a links text (and, with answers, hits with one), next to the
                                old coverage that counted own facts and neighbourhood too
  4. faithfulness audit         50 texts (random.Random(2026)), every statement checked again from the raw inputs with
                                its own SQL (the link checks of faithfulness.py), plus altered copies that must be rejected
Writes reports/paper/dated_evidence_<split>.md and .jsonl (one line per audited text).
usage: python -X utf8 scripts/paper/dated_evidence.py [--split test|val] [--check] [--no-answers]
       --check: first 100 questions, writes nothing, reads no answers (to check that it runs)
"""
import argparse
import json
import os
import random
import re
from collections import defaultdict

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from common import OUT, ROOT, predictions, write
import kg_match as km  # noqa: E402  (common.py put scripts/ on the path)
import rank_data as rd  # noqa: E402

METHOD = "cf_kg_ltr_clean_kg_match_no_undated"
N_SAMPLE, SEED = 50, 2026
LABEL_SIZE = km.LABEL_SIZE
I = f"{ROOT}/data/inputs".replace("\\", "/")
RATIO = re.compile(r"\(x([\d.]+)\)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="test", choices=["test", "val"])
    ap.add_argument("--check", action="store_true", help="first 100 questions, write nothing, read no answers")
    ap.add_argument("--no-answers", action="store_true", help="skip the coverage line on hits")
    args = ap.parse_args()
    split, ok_col = args.split, ("ok_strict" if args.split == "test" else "ok_strict_val")
    qs = rd.load_questions(ROOT, split)
    if args.check:
        qs = qs[:100]
    top = predictions(METHOD, split)              # validation: common.predictions reads the out-of-fold file
    top = {q["qid"]: top[q["qid"]] for q in qs}

    # ------------------------------------------------ 1. links text for every top-ten item
    kg = km.KG(ROOT, split)
    ls = km.Listeners(ROOT, kg, qs)
    texts = {}
    for k, q in enumerate(qs):
        dense = [M[k].toarray().ravel() for M in (ls.weight, ls.plays, ls.via_artist, ls.via_label)]
        for c in top[q["qid"]]:
            j = q["candidates"].index(c)
            texts[(q["qid"], c)] = km.links_text(kg, ls, k, ls.candidates[k, j], *dense)
    print(f"{len(texts):,} top-ten items, {sum(1 for t in texts.values() if t):,} with a links text", flush=True)

    # ------------------------------------------------ 2. consistency with KG match's links column
    con = duckdb.connect()
    con.execute("SET enable_progress_bar=false")
    kgm_path = f"{ROOT}/data/processed/kg_match_{split}.parquet".replace("\\", "/")
    old = {}
    if os.path.exists(kgm_path):
        old = {(q, c): (own, links, around) for q, c, own, links, around in con.execute(
            f"SELECT qid, candidate, own, links, around FROM read_parquet('{kgm_path}') WHERE own IS NOT NULL").fetchall()
            if (q, c) in texts}                               # own IS NOT NULL: the 40 best of KG match, which got texts
        same = sum((texts[key] or None) == (v[1] or None) for key, v in old.items())
        consistency = f"{same} of {len(old)} items that KG match also explained have the same links text"
    else:
        consistency = f"{kgm_path} not found (made by kg_match.py): no comparison with KG match's texts"
    print("check:", consistency, flush=True)

    # ------------------------------------------------ 3. coverage
    def over(t):
        return any(float(x) >= km.TYPICAL for x in RATIO.findall(t or ""))
    n_items = len(texts)
    n_link = sum(1 for t in texts.values() if t)
    n_old_any = sum(1 for key in texts if key in old and (old[key][1] or over(old[key][0]) or over(old[key][2])))
    n_old_link = sum(1 for key in texts if key in old and old[key][1])
    hits = None
    if not (args.check or args.no_answers):
        with open(f"{ROOT}/data/answer_key/answers_{split}.jsonl", encoding="utf-8") as f:
            answer = {r["qid"]: r["positive"] for r in map(json.loads, f)}
        hk = [(q, answer[q]) for q in top if answer[q] in top[q]]
        hits = {"hits": len(hk), "with_links_text": sum(1 for key in hk if texts[key]),
                "old_any_reason": sum(1 for key in hk if key in old and (old[key][1] or over(old[key][0]) or over(old[key][2])))}

    # ------------------------------------------------ 4. audit: every link statement of 50 texts, from the raw inputs
    items = sorted(key for key, t in texts.items() if t)
    sample = sorted(random.Random(SEED).sample(items, min(N_SAMPLE, len(items))))
    qmap = {q["qid"]: q for q in qs}
    users = sorted({qmap[q]["user_id"] for q, _ in sample})
    con.execute(f"""CREATE TABLE pool AS SELECT p.artist, coalesce(t.name, p.name) AS name
                    FROM read_parquet('{I}/artist_popularity_2024.parquet') p
                    LEFT JOIN read_parquet('{I}/kg/artist_attributes.parquet') t USING (artist)""")
    con.execute(f"CREATE TABLE e AS SELECT src, dst, phrase FROM read_parquet('{I}/kg/edges_artist/*.parquet') WHERE {ok_col}")
    con.execute(f"""CREATE TABLE el AS SELECT DISTINCT e.artist, e.label FROM read_parquet('{I}/kg/edges_label/*.parquet') e
                    JOIN pool USING (artist) WHERE e.{ok_col}""")
    con.execute("CREATE TABLE lsize AS SELECT label, count(*) AS size FROM el GROUP BY 1")
    con.execute(f"CREATE TABLE lname AS SELECT label, name FROM read_parquet('{I}/kg/labels.parquet')")
    con.execute(f"CREATE TABLE nname AS SELECT id, name FROM read_parquet('{I}/kg/nodes/*.parquet') WHERE kind = 'artist'")
    con.execute(f"""CREATE TABLE h AS SELECT h.user_id, h.artist, h.plays_2024 AS plays
                    FROM read_parquet('{I}/user_history_2024/*.parquet') h JOIN pool USING (artist)
                    WHERE h.user_id IN ({",".join(map(str, users)) or "NULL"})""")
    phrases = sorted((r[0] for r in con.execute("SELECT DISTINCT phrase FROM e").fetchall()), key=len, reverse=True)

    def check_link(user, c, s):
        """(kind, ok, detail): the checks of scripts/paper/faithfulness.py, with this split's KG cut"""
        m = re.fullmatch(r'on label "(.*)" \((\d+) artists\) with (.+?) \[(\d+)\](?:, (.+?) \[(\d+)\])?(?: and (\d+) more)?', s)
        if m:
            lname, size, a, pa_, b, pb, more = m.groups()
            mates = [(a, int(pa_))] + ([(b, int(pb))] if b else [])
            labels = con.execute("SELECT label FROM lname WHERE name IS NOT DISTINCT FROM ?",
                                 [None if lname == "(label name unknown)" else lname]).fetchall()
            for (L,) in labels:
                on = con.execute("SELECT count(*) FROM el WHERE artist = ? AND label = ?", [c, L]).fetchone()[0]
                sz = (con.execute("SELECT size FROM lsize WHERE label = ?", [L]).fetchone() or [0])[0]
                theirs = con.execute("""SELECT p.name, h.plays FROM el JOIN h ON h.artist = el.artist AND h.user_id = ?
                                        JOIN pool p ON p.artist = el.artist WHERE el.label = ?""", [user, L]).fetchall()
                if (on and sz == int(size) and LABEL_SIZE[0] <= sz <= LABEL_SIZE[1]
                        and all(x in theirs for x in mates) and len(theirs) == len(mates) + int(more or 0)):
                    return "label", True, ""
            return "label", False, f"label {lname!r}: {len(labels)} labels with that name, none matches"
        for p1 in (p for p in phrases if s.startswith(p + " ")):
            rest = s[len(p1) + 1:]
            m = re.fullmatch(r"(.+) \((.+)\)", rest)
            if m:
                mid, inner = m.groups()
                for p2 in (p for p in phrases if inner.startswith(p + " ")):
                    m2 = re.fullmatch(r"(.+) \[(\d+)\]", inner[len(p2) + 1:])
                    if m2 and con.execute("""SELECT count(*) FROM e e1 JOIN e e2 ON e2.src = e1.dst
                            JOIN h ON h.artist = e2.dst AND h.user_id = ? JOIN pool p ON p.artist = e2.dst
                            LEFT JOIN pool pm ON pm.artist = e1.dst LEFT JOIN nname nm ON nm.id = e1.dst
                            WHERE e1.src = ? AND e1.phrase = ? AND e2.phrase = ? AND p.name = ? AND h.plays = ?
                              AND coalesce(pm.name, nm.name, '(name unknown)') = ?""",
                            [user, c, p1, p2, m2.group(1), int(m2.group(2)), mid]).fetchone()[0]:
                        return "via artist", True, ""
            m = re.fullmatch(r"(.+) \[(\d+)\]", rest)
            if m and con.execute("""SELECT count(*) FROM e JOIN h ON h.artist = e.dst AND h.user_id = ?
                    JOIN pool p ON p.artist = e.dst WHERE e.src = ? AND e.phrase = ? AND p.name = ? AND h.plays = ?""",
                    [user, c, p1, m.group(1), int(m.group(2))]).fetchone()[0]:
                return "direct", True, ""
        kind = "via artist" if re.search(r"\(.+\[\d+\]\)$", s) else "direct"
        return kind, False, "no edge or play count matches"

    def bump(s, pattern):
        m = re.search(pattern, s or "")
        return None if not m else s[:m.start(1)] + str(int(m.group(1)) + 1) + s[m.end(1):]

    rows, tally, caught = [], defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0])
    for q, c in sample:
        user = qmap[q]["user_id"]
        res = {"qid": q, "candidate": c, "cf_kg_rank": top[q].index(c) + 1, "links": texts[(q, c)], "problems": []}
        for s in texts[(q, c)].split("; "):
            kind, ok, detail = check_link(user, c, s)
            tally[kind][0] += 1
            tally[kind][1] += ok
            if not ok:
                res["problems"].append(f"{s!r}: {detail}")
            for what, pat in (("play count", r"\[(\d+)\]"), ("label size", r"\((\d+) artists\)")):
                bad = bump(s, pat)
                if bad:
                    caught[f"{what} +1"][0] += 1
                    caught[f"{what} +1"][1] += not check_link(user, c, bad)[1]
        res["ok"] = not res["problems"]
        rows.append(res)
    ok_texts = sum(r["ok"] for r in rows)
    print(f"audit: {ok_texts} of {len(rows)} texts confirmed; " +
          ", ".join(f"{k} {v[1]}/{v[0]}" for k, v in sorted(tally.items())) + "; altered copies rejected: " +
          ", ".join(f"{k} {v[1]}/{v[0]}" for k, v in sorted(caught.items())), flush=True)
    if args.check:
        print("check: done, nothing written, no answers read")
        return

    # ------------------------------------------------ write
    os.makedirs(f"{ROOT}/data/processed", exist_ok=True)
    keys = sorted(texts)
    pq.write_table(pa.table({"qid": [k[0] for k in keys], "candidate": [k[1] for k in keys],
                             "cf_kg_rank": pa.array([top[k[0]].index(k[1]) + 1 for k in keys], pa.int16()),
                             "links": [texts[k] or None for k in keys]}),
                   f"{ROOT}/data/processed/cf_kg_dated_evidence_{split}.parquet", compression="zstd")
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, f"dated_evidence_{split}.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    def pct(a, b):
        return f"{a:,} of {b:,} ({100 * a / b:.1f}%)" if b else "-"
    L = [f"# Evidence with time stamps only: time-valid CF+KG ({METHOD}), {split}", "",
         "Every item of the top ten gets the links text of kg_match.links_text: edges of the candidate in the "
         f"{split}-cut KG ({ok_col}) to artists the user played in 2024, with the play counts. No own facts and no "
         "neighbourhood (genres, area, era, type have no time stamps).", "",
         f"Check: {consistency}.", "",
         "## Coverage", "", "| | items of the top ten | with a text that has a reason |", "|---|---|---|",
         f"| now: links only, every item | {n_items:,} | {pct(n_link, n_items)} |",
         f"| before: KG match's texts (links, or own / neighbourhood facts >= {km.TYPICAL}x), its 40 best only | {n_items:,} | "
         f"{pct(n_old_any, n_items)} |",
         f"| before, links only | {n_items:,} | {pct(n_old_link, n_items)} |"]
    if hits:
        L += ["", f"Hits (the answer in the top ten): {hits['hits']:,}. With a links text now: "
                  f"{pct(hits['with_links_text'], hits['hits'])}; with any reason before (facts included): "
                  f"{pct(hits['old_any_reason'], hits['hits'])}."]
    L += ["", f"## Faithfulness audit: {len(rows)} texts (random.Random({SEED})), every statement from the raw inputs", "",
          f"Texts with every statement confirmed: {ok_texts} / {len(rows)}", "",
          "| statement | checked | confirmed |", "|---|---|---|"]
    L += [f"| link: {k} | {v[0]} | {v[1]} |" for k, v in sorted(tally.items())]
    L += ["", "Altered copies of the same statements (the check must reject them):", "",
          "| alteration | altered | rejected |", "|---|---|---|"]
    L += [f"| {k} | {v[0]} | {v[1]} |" for k, v in sorted(caught.items())]
    L += ["", "## Problems", ""] + ([f"- {r['qid']} {r['candidate']}: " + "; ".join(r["problems"]) for r in rows if r["problems"]]
                                    or ["none"])
    write(f"dated_evidence_{split}.md", "\n".join(L))
    with open(os.path.join(OUT, f"dated_evidence_{split}.json"), "w", encoding="utf-8") as f:
        json.dump({"items": n_items, "with_links_text": n_link, "old_any_reason": n_old_any, "old_links": n_old_link,
                   "hits": hits, "consistency": consistency, "audit": {k: v for k, v in tally.items()},
                   "texts_confirmed": [ok_texts, len(rows)], "altered_rejected": {k: v for k, v in caught.items()}}, f, indent=1)


if __name__ == "__main__":
    main()
