"""Faithfulness audit of the evidence texts shown with a CF+KG version's top ten on test. Reads no answers.

The sample comes from the time-valid CF+KG (the report's main result since 12/09) unless argv[1] is "CF+KG",
the version with undated facts (the 12/08 audit; its files end in _full).

scripts/kg_match.py writes the texts (columns own, links, around of data/processed/kg_match_test.parquet; only the 40
best candidates of KG match per question get one). This script draws 50 texts shown with that top ten
(random.Random(2026)) and checks every statement again from the raw inputs, with its own code (SQL and plain Python,
not the sparse matrices of kg_match.py):
  links   'co-credited with X [13]'  an edge with that phrase between the candidate and X in the test-cut KG
                                     (edges_artist.ok_strict), and 13 = the user's 2024 plays of X
          'P1 M (P2 X [n])'          both edges in the test-cut KG, n = the user's 2024 plays of X
          'on label "L" (s artists) with A [a], B [b] and k more'
                                     the candidate is on L in the test-cut KG (edges_label.ok_strict); s = artists played
                                     in 2024 on L at that cut; A and B on L with those plays; k = the user's other artists on L
  own     type, area, begin year and genres = data/inputs/kg/artist_attributes.parquet (undated, 2026 dump)
  around  the 3 most common genres and the most common area among the candidate's KG neighbours and label-mates
  (xN)    how over-represented a genre or area is in the user's 2024 profile, recomputed from the formula of Section 4.1
own and around are rebuilt as whole strings and compared character by character; links are checked statement by statement.
Usage, from the repository root: python -X utf8 scripts/paper/faithfulness.py [CF+KG]
Writes reports/paper/faithfulness_test.md and faithfulness_test.jsonl (one line per sampled text); with CF+KG the
files end in _full.
"""
import json
import math
import os
import random
import re
import sys
from collections import defaultdict

import duckdb

from common import OUT, ROOT, predictions, questions, write

SPLIT, N_SAMPLE, SEED = "test", 50, 2026
REL_W = {"member_of": 1.0, "collaboration": 0.9, "co_credited": 0.8, "other": 0.3}
LABEL_SIZE = (2, 500)
TYPICAL, KAPPA, NICHE = 1.5, 1.0, 0.5
I = f"{ROOT}/data/inputs"
METHODS = {"CF+KG": "cf_kg_ltr_clean_kg_match", "CF+KG no undated": "cf_kg_ltr_clean_kg_match_no_undated"}
SAMPLE_FROM = sys.argv[1] if len(sys.argv) > 1 else "CF+KG no undated"
SUFFIX = "" if SAMPLE_FROM == "CF+KG no undated" else "_full"

con = duckdb.connect()
qs = questions(SPLIT)
tops = {m: predictions(stem, SPLIT) for m, stem in METHODS.items()}
ev = {(q, c): (r, own, links, around) for q, c, r, own, links, around in con.execute(
    f"SELECT qid, candidate, rank, own, links, around FROM read_parquet('{ROOT}/data/processed/kg_match_{SPLIT}.parquet') "
    "WHERE own IS NOT NULL").fetchall()}
RATIO = re.compile(r"\(x([\d.]+)\)")


def over(text):
    return any(float(x) >= TYPICAL for x in RATIO.findall(text or ""))


# ---------------------------------------------------------------- coverage over all top-ten items (no sampling)
coverage = {}
for m, top in tops.items():
    n = {"items": 0, "text": 0, "link": 0, "fact": 0, "none": 0}
    for q in sorted(top):
        for c in top[q]:
            n["items"] += 1
            e = ev.get((q, c))
            if e is None:
                continue
            n["text"] += 1
            link, fact = bool(e[2]), over(e[1]) or over(e[3])
            n["link"] += link
            n["fact"] += fact and not link
            n["none"] += not (link or fact)
    coverage[m] = n

# ---------------------------------------------------------------- the sample
items = sorted((q, c) for q in sorted(tops[SAMPLE_FROM]) for c in tops[SAMPLE_FROM][q]
               if (q, c) in ev and any(ev[(q, c)][1:]))
sample = sorted(random.Random(SEED).sample(items, N_SAMPLE))
users = sorted({qs[q]["user_id"] for q, _ in sample})
cands = sorted({c for _, c in sample})

con.execute(f"""CREATE TABLE pool AS SELECT p.artist, coalesce(t.name, p.name) AS name,
                greatest(coalesce(p.listeners_2024, 1), 1)::DOUBLE AS listeners, coalesce(p.popularity_class = 'cold', false) AS cold,
                t.type, t.area, t.begin_year, t.genres
                FROM read_parquet('{I}/artist_popularity_2024.parquet') p
                LEFT JOIN read_parquet('{I}/kg/artist_attributes.parquet') t USING (artist)""")
con.execute(f"CREATE TABLE e AS SELECT src, dst, rel, phrase FROM read_parquet('{I}/kg/edges_artist/*.parquet') WHERE ok_strict")
con.execute(f"""CREATE TABLE el AS SELECT DISTINCT e.artist, e.label FROM read_parquet('{I}/kg/edges_label/*.parquet') e
                JOIN pool USING (artist) WHERE e.ok_strict""")
con.execute("CREATE TABLE lsize AS SELECT label, count(*) AS size FROM el GROUP BY 1")
con.execute(f"CREATE TABLE lname AS SELECT label, name FROM read_parquet('{I}/kg/labels.parquet')")
con.execute(f"CREATE TABLE nname AS SELECT id, name FROM read_parquet('{I}/kg/nodes/*.parquet') WHERE kind = 'artist'")
con.execute(f"""CREATE TABLE h AS SELECT h.user_id, h.artist, h.plays_2024 AS plays
                FROM read_parquet('{I}/user_history_2024/*.parquet') h JOIN pool USING (artist)
                WHERE h.user_id IN ({",".join(map(str, users))})""")
PHRASES = sorted((r[0] for r in con.execute("SELECT DISTINCT phrase FROM e").fetchall()), key=len, reverse=True)

# facts of every pool artist (genre, area), as kg_match builds them
facts = {"genre": defaultdict(set), "area": defaultdict(set)}
attrs = {}
for a, name, typ, area, year, genres, cold in con.execute(
        "SELECT artist, name, type, area, begin_year, genres, cold FROM pool").fetchall():
    gs = [g for g in (genres or "").split("|") if g]
    for g in gs:
        facts["genre"][a].add(g)
    if area:
        facts["area"][a].add(area)
    if a in cands:
        attrs[a] = (name, typ, area, year or 0, gs)
cold_set = {r[0] for r in con.execute("SELECT artist FROM pool WHERE cold").fetchall()}
listeners = dict(con.execute("SELECT artist, listeners FROM pool").fetchall())
base = {}
for kind in facts:
    known = sum(1 for a in cold_set if facts[kind].get(a))
    cnt = defaultdict(int)
    for a in cold_set:
        for v in facts[kind].get(a, ()):
            cnt[v] += 1
    base[kind] = (cnt, known)


def log_lifts(user):
    """value -> log over-representation in this user's 2024 profile (kg_match.Listeners, re-implemented)"""
    rows = con.execute("SELECT artist, plays FROM h WHERE user_id = ?", [user]).fetchall()
    f = {a: math.log2(1 + p) for a, p in rows}
    raw = {a: f[a] * listeners[a] ** -NICHE for a in f}
    scale = sum(f.values()) / sum(raw.values())
    w = {a: raw[a] * scale for a in raw}
    out = {}
    for kind in facts:
        cnt, known = base[kind]
        total = sum(w[a] for a in w if facts[kind].get(a))
        got = defaultdict(float)
        for a in w:
            for v in facts[kind].get(a, ()):
                got[v] += w[a]
        out[kind] = lambda v, got=got, total=total, cnt=cnt, known=known: math.log(
            (got.get(v, 0.0) + KAPPA) / (total * (cnt.get(v, 0) + 1.0) / (known + 1.0) + KAPPA))
    return out


def lift_text(L):
    lift = math.exp(L)
    if 1 / TYPICAL < lift < TYPICAL:
        return ""
    return f" (x{lift:.0f})" if lift >= TYPICAL or lift < 0.05 else f" (x{lift:.1f})"


def own_rebuilt(c, L):
    name, typ, area, year, gs = attrs[c]
    head = [typ.lower()] if typ else []
    if area:
        head.append(area + lift_text(L["area"](area)))
    if 1850 <= year <= 2025:
        head.append(("born" if typ == "Person" else "formed") + f" {year}")
    parts = [", ".join(head)] if head else []
    if gs:
        parts.append("genres: " + ", ".join(g + lift_text(L["genre"](g)) for g in gs))
    return " | ".join(parts)


def shares(c, kind):
    """value shares among the candidate's KG neighbours (edge weights) and label-mates (1 / label size), as kg_match"""
    F = facts[kind]
    nb = defaultdict(float)
    for n, w in con.execute("""SELECT e.dst, max(CASE rel WHEN 'member_of' THEN 1.0 WHEN 'collaboration' THEN 0.9
                               WHEN 'co_credited' THEN 0.8 ELSE 0.3 END)::DOUBLE FROM e JOIN pool p ON p.artist = e.dst
                               WHERE e.src = ? GROUP BY 1""", [c]).fetchall():
        for v in F.get(n, ()):
            nb[v] += w
    lab, total_inv = defaultdict(float), 0.0
    for label, size in con.execute(f"""SELECT el.label, s.size FROM el JOIN lsize s USING (label)
                                       WHERE el.artist = ? AND s.size BETWEEN {LABEL_SIZE[0]} AND {LABEL_SIZE[1]}""", [c]).fetchall():
        total_inv += 1.0 / size
        for (a,) in con.execute("SELECT artist FROM el WHERE label = ?", [label]).fetchall():
            for v in F.get(a, ()):
                lab[v] += 1.0 / size
    for v in F.get(c, ()):
        lab[v] -= total_inv
    lab = {v: s for v, s in lab.items() if s >= 1e-12}
    out = []
    for d in (nb, lab):
        t = sum(d.values())
        if t > 0:
            out.append({v: s / t for v, s in d.items()})
    return out


def around_rebuilt(c, L):
    out = []
    for kind, top in (("genre", 3), ("area", 1)):
        places = shares(c, kind)
        share = defaultdict(float)
        for p in places:
            for v, s in p.items():
                share[v] += s / len(places)
        for v in sorted(share, key=lambda v: (-round(share[v], 9), v))[:top]:
            out.append(v + lift_text(L[kind](v)))
    return ", ".join(out)


# ---------------------------------------------------------------- the links, statement by statement
def check_link(user, c, s):
    """(kind, ok, detail). Tries every way to read the phrase, because some phrases begin with others"""
    m = re.fullmatch(r'on label "(.*)" \((\d+) artists\) with (.+?) \[(\d+)\](?:, (.+?) \[(\d+)\])?(?: and (\d+) more)?', s)
    if m:
        lname, size, a, pa, b, pb, more = m.groups()
        mates = [(a, int(pa))] + ([(b, int(pb))] if b else [])
        labels = con.execute("SELECT label FROM lname WHERE name IS NOT DISTINCT FROM ?",
                             [None if lname == "(label name unknown)" else lname]).fetchall()
        for (L,) in labels:
            on = con.execute("SELECT count(*) FROM el WHERE artist = ? AND label = ?", [c, L]).fetchone()[0]
            sz = (con.execute("SELECT size FROM lsize WHERE label = ?", [L]).fetchone() or [0])[0]
            theirs = con.execute("""SELECT p.name, h.plays FROM el JOIN h ON h.artist = el.artist AND h.user_id = ?
                                    JOIN pool p ON p.artist = el.artist WHERE el.label = ?""", [user, L]).fetchall()
            ok = (on and sz == int(size) and LABEL_SIZE[0] <= sz <= LABEL_SIZE[1]
                  and all(x in theirs for x in mates) and len(theirs) == len(mates) + int(more or 0))
            if ok:
                return "label", True, ""
        return "label", False, f"label {lname!r}: {len(labels)} labels with that name, none matches"
    for p1 in (p for p in PHRASES if s.startswith(p + " ")):
        rest = s[len(p1) + 1:]
        m = re.fullmatch(r"(.+) \((.+)\)", rest)
        if m:  # via an artist: P1 M (P2 X [n])
            mid, inner = m.groups()
            for p2 in (p for p in PHRASES if inner.startswith(p + " ")):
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


# ---------------------------------------------------------------- audit
rows, tally = [], defaultdict(lambda: [0, 0])
for q, c in sample:
    user = qs[q]["user_id"]
    r, own, links, around = ev[(q, c)]
    L = log_lifts(user)
    res = {"qid": q, "candidate": c, "name": attrs[c][0], "cf_kg_rank": tops[SAMPLE_FROM][q].index(c) + 1,
           "kg_match_rank": r, "own": own, "links": links, "around": around, "problems": []}
    if own:
        ok = own == own_rebuilt(c, L)
        tally["own facts"][0] += 1
        tally["own facts"][1] += ok
        if not ok:
            res["problems"].append(f"own: rebuilt {own_rebuilt(c, L)!r}")
    if around:
        ok = around == around_rebuilt(c, L)
        tally["neighbourhood"][0] += 1
        tally["neighbourhood"][1] += ok
        if not ok:
            res["problems"].append(f"around: rebuilt {around_rebuilt(c, L)!r}")
    for s in (links.split("; ") if links else []):
        kind, ok, detail = check_link(user, c, s)
        tally[f"link: {kind}"][0] += 1
        tally[f"link: {kind}"][1] += ok
        if not ok:
            res["problems"].append(f"link {s!r}: {detail}")
    n_ratio = len(RATIO.findall(own or "")) + len(RATIO.findall(around or ""))
    tally["ratios (xN) inside own and around"][0] += n_ratio
    res["ok"] = not res["problems"]
    rows.append(res)

# ---------------------------------------------------------------- negative control: the checks must reject altered texts
def bump(s, pattern):
    """add 1 to the first number that the pattern captures; None when there is none"""
    m = re.search(pattern, s or "")
    if not m:
        return None
    return s[:m.start(1)] + str(int(float(m.group(1))) + 1) + s[m.end(1):]


caught = defaultdict(lambda: [0, 0])
for q, c in sample:
    user = qs[q]["user_id"]
    _, own, links, around = ev[(q, c)]
    L = log_lifts(user)
    for s in (links.split("; ") if links else []):
        for what, pat in (("play count", r"\[(\d+)\]"), ("label size", r"\((\d+) artists\)")):
            bad = bump(s, pat)
            if bad:
                caught[f"link {what} +1"][0] += 1
                caught[f"link {what} +1"][1] += not check_link(user, c, bad)[1]
    for name, text, rebuild in (("own", own, own_rebuilt), ("neighbourhood", around, around_rebuilt)):
        bad = bump(text, r"\(x(\d+)")
        if bad:
            caught[f"{name} ratio +1"][0] += 1
            caught[f"{name} ratio +1"][1] += bad != rebuild(c, L)
        items_ = (text or "").split(", ")
        if len(items_) > 1 and items_[0] != items_[1]:
            swapped = ", ".join([items_[1], items_[0]] + items_[2:])
            caught[f"{name} first two items swapped"][0] += 1
            caught[f"{name} first two items swapped"][1] += swapped != rebuild(c, L)

os.makedirs(OUT, exist_ok=True)
with open(os.path.join(OUT, f"faithfulness_{SPLIT}{SUFFIX}.jsonl"), "w", encoding="utf-8") as f:
    for res in rows:
        f.write(json.dumps(res, ensure_ascii=False) + "\n")

ok_texts = sum(r["ok"] for r in rows)
lines = [f"# Faithfulness audit ({SPLIT}): {N_SAMPLE} evidence texts shown with {SAMPLE_FROM}'s top ten, seed {SEED}", "",
         f"Texts with every statement confirmed from the raw inputs: {ok_texts} / {N_SAMPLE}", "",
         "| statement | checked | confirmed | dated? |", "|---|---|---|---|"]
for k in sorted(tally):
    n, ok = tally[k]
    dated = "yes: test-cut KG edges and 2024 plays" if k.startswith("link") else "no: 2026 dump attributes"
    if k.startswith("ratios"):
        lines.append(f"| {k} | {n} | (inside the two rows above) | no |")
    else:
        lines.append(f"| {k} | {n} | {ok} | {dated} |")
lines += ["", "## Negative control: altered copies of the same texts", "", "| alteration | altered | rejected |", "|---|---|---|"]
lines += [f"| {k} | {n} | {bad} |" for k, (n, bad) in sorted(caught.items())]
lines += ["", "## Coverage: every item of the top ten (no sampling)", "",
          "| method | items | with a text | link | fact >= 1.5x only | neither |", "|---|---|---|---|---|---|"]
for m, n in coverage.items():
    lines.append(f"| {m} | {n['items']:,} | {n['text']:,} ({100 * n['text'] / n['items']:.1f}%) | "
                 f"{n['link']:,} ({100 * n['link'] / n['items']:.1f}%) | {n['fact']:,} ({100 * n['fact'] / n['items']:.1f}%) | "
                 f"{n['none']:,} ({100 * n['none'] / n['items']:.1f}%) |")
lines += ["", "Items without a text are outside KG match's 40 best candidates of the question.", "",
          "## Problems", ""]
lines += [f"- {r['qid']} {r['name']}: " + "; ".join(r["problems"]) for r in rows if r["problems"]] or ["none"]
write(f"faithfulness_{SPLIT}{SUFFIX}.md", "\n".join(lines))
