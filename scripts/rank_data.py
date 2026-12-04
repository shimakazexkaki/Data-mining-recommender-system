"""rank_data: method-side data loading shared by the LLM rankers (llm_rank.py) and the B3 wiki builder.

Reads ONLY method-side files:
  data/inputs/      questions, user_history_2024, artist_popularity_2024, kg/, kg_paths_*
  data/processed/   files that methods themselves produced from data/inputs (e.g. the B3 wiki)
Never reads data/answer_key/ or data/analysis/.
"""
import hashlib
import json
import os
import re

import duckdb

LIKED_MIN_PLAYS = 5   # config/manifest.json: liked artists = >= 5 plays in 2024
LIKED_TOP_K = 20      # the top-20 liked artists (by plays) go into the prompt
LABELS_COLUMN = {"val": "top_labels_val", "test": "top_labels"}   # each split its own cut


def _con():
    con = duckdb.connect()
    con.execute("SET enable_progress_bar=false")
    return con


def load_questions(root, split):
    with open(f"{root}/data/inputs/questions_{split}.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def select_questions(questions, limit=None, salt="dev"):
    """A fixed, random-looking order (md5 of qid), so `--limit N` gives the same N questions to every
    method and every run. Without a limit all questions are returned (in that order)."""
    qs = sorted(questions, key=lambda q: hashlib.md5(f"{salt}|{q['qid']}".encode()).hexdigest())
    return qs[:limit] if limit else qs


def load_liked(root, user_ids, top_k=LIKED_TOP_K, min_plays=LIKED_MIN_PLAYS):
    """user_id -> [(artist, plays_2024), ...] best first (ties broken by MBID, deterministic)."""
    con = _con()
    con.execute("CREATE TABLE u (user_id BIGINT)")
    con.executemany("INSERT INTO u VALUES (?)", [(int(x),) for x in set(user_ids)])
    rows = con.execute(f"""
        SELECT user_id, artist, plays_2024 FROM (
          SELECT h.*, row_number() OVER (PARTITION BY h.user_id ORDER BY h.plays_2024 DESC, h.artist) AS r
          FROM read_parquet('{root}/data/inputs/user_history_2024/*.parquet') h JOIN u USING (user_id)
          WHERE h.plays_2024 >= {int(min_plays)})
        WHERE r <= {int(top_k)} ORDER BY user_id, r""").fetchall()
    out = {}
    for uid, a, p in rows:
        out.setdefault(uid, []).append((a, p))
    return out


def load_attrs(root, artists, split):
    """artist -> dict(name, type, area, begin_year, genres[list], labels[list])  (kg/artist_attributes.parquet).
    The labels are the main ones at the start of `split`. The other attributes have no time stamp."""
    con = _con()
    con.execute("CREATE TABLE a (artist VARCHAR)")
    con.executemany("INSERT INTO a VALUES (?)", [(x,) for x in set(artists)])
    rows = con.execute(f"""
        SELECT t.artist, coalesce(t.name, p.name), t.type, t.area, t.begin_year, t.genres, t.{LABELS_COLUMN[split]}
        FROM a JOIN read_parquet('{root}/data/inputs/kg/artist_attributes.parquet') t USING (artist)
        LEFT JOIN read_parquet('{root}/data/inputs/artist_popularity_2024.parquet') p USING (artist)""").fetchall()
    out = {}
    for a, name, typ, area, by, genres, labels in rows:
        out[a] = dict(name=name, type=typ, area=area, begin_year=by,
                      genres=[g for g in (genres or "").split("|") if g],
                      labels=[x.strip() for x in (labels or "").split(" | ") if x.strip()])
    return out


def load_paths(root, split, qids, suffix=""):
    """(qid, candidate) -> [path_text, ...] in path_rank order (at most 3; from kg_paths_<split><suffix>.parquet)."""
    con = _con()
    con.execute("CREATE TABLE q (qid VARCHAR)")
    con.executemany("INSERT INTO q VALUES (?)", [(x,) for x in set(qids)])
    rows = con.execute(f"""
        SELECT p.qid, p.candidate, p.path_text
        FROM read_parquet('{root}/data/inputs/kg_paths_{split}{suffix}.parquet') p JOIN q USING (qid)
        ORDER BY p.qid, p.candidate, p.path_rank""").fetchall()
    out = {}
    for qid, c, t in rows:
        out.setdefault((qid, c), []).append(t)
    return out


def load_path_details(root, split, qids, suffix=""):
    """(qid, candidate) -> [(path_text, via, rel1, rel2), ...] in path_rank order (for llm_rank.py --path-strength)."""
    con = _con()
    con.execute("CREATE TABLE q (qid VARCHAR)")
    con.executemany("INSERT INTO q VALUES (?)", [(x,) for x in set(qids)])
    rows = con.execute(f"""
        SELECT p.qid, p.candidate, p.path_text, p.via, p.rel1, p.rel2
        FROM read_parquet('{root}/data/inputs/kg_paths_{split}{suffix}.parquet') p JOIN q USING (qid)
        ORDER BY p.qid, p.candidate, p.path_rank""").fetchall()
    out = {}
    for qid, c, t, via, r1, r2 in rows:
        out.setdefault((qid, c), []).append((t, via, r1, r2))
    return out


def load_path_scores(root, split, qids, suffix=""):
    """(qid, candidate) -> sum of its path scores (the KG-only score of kg_only_rank.py / kg05)."""
    con = _con()
    con.execute("CREATE TABLE q (qid VARCHAR)")
    con.executemany("INSERT INTO q VALUES (?)", [(x,) for x in set(qids)])
    rows = con.execute(f"""
        SELECT p.qid, p.candidate, sum(p.score)
        FROM read_parquet('{root}/data/inputs/kg_paths_{split}{suffix}.parquet') p JOIN q USING (qid)
        GROUP BY 1, 2""").fetchall()
    return {(qid, c): s for qid, c, s in rows}


def match_path(root, split, what=""):
    return f"{root}/data/processed/kg_match_{what}{split}.parquet"


def load_match(root, split, qids):
    """What kg_match.py wrote for llm_rank.py --method match:
    (qid, candidate) -> dict(rank, p, own, links, around) for all 100 candidates, and qid -> the listener's taste in words."""
    con = _con()
    con.execute("CREATE TABLE q (qid VARCHAR)")
    con.executemany("INSERT INTO q VALUES (?)", [(x,) for x in set(qids)])
    rows = con.execute(f"""SELECT m.qid, m.candidate, m.rank, m.p, m.own, m.links, m.around
                           FROM read_parquet('{match_path(root, split)}') m JOIN q USING (qid)""").fetchall()
    taste = con.execute(f"""SELECT t.qid, t.taste FROM read_parquet('{match_path(root, split, "taste_")}') t
                            JOIN q USING (qid)""").fetchall()
    return {(r[0], r[1]): dict(zip(("rank", "p", "own", "links", "around"), r[2:])) for r in rows}, dict(taste)


def load_neighbors(root, artists, per_artist=8):
    """artist -> [(phrase, neighbour name), ...] from the strict KG, most specific relations first.
    Used only as input facts for the B3 wiki pages."""
    con = _con()
    con.execute("CREATE TABLE a (artist VARCHAR)")
    con.executemany("INSERT INTO a VALUES (?)", [(x,) for x in set(artists)])
    rows = con.execute(f"""
        WITH e AS (
          SELECT e.src, e.phrase, n.name,
                 row_number() OVER (PARTITION BY e.src ORDER BY
                   CASE e.rel WHEN 'member_of' THEN 0 WHEN 'collaboration' THEN 1 WHEN 'other' THEN 2 ELSE 3 END,
                   n.name, e.dst) AS r
          FROM read_parquet('{root}/data/inputs/kg/edges_artist/*.parquet') e
          JOIN a ON a.artist = e.src
          JOIN read_parquet('{root}/data/inputs/kg/nodes/*.parquet') n ON n.id = e.dst
          WHERE e.ok_strict AND n.name IS NOT NULL)
        SELECT src, phrase, name FROM e WHERE r <= {int(per_artist)} ORDER BY src, r""").fetchall()
    out = {}
    for a, ph, nm in rows:
        out.setdefault(a, []).append((ph, nm))
    return out


def wiki_path(root, tag):
    return f"{root}/data/processed/wiki_{tag}.jsonl"


def load_wiki(root, tag):
    """artist -> profile text (latest successful record wins)."""
    p = wiki_path(root, tag)
    out = {}
    if not os.path.exists(p):
        return out
    with open(p, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("error") is None and r.get("profile"):
                out[r["artist"]] = r["profile"]
    return out


_CJK = re.compile(r"[　-鿿가-힯豈-﫿＀-￯]")


def approx_tokens(text):
    """Rough Llama-3 token estimate for planning (real counts come from the server's usage numbers)."""
    n_cjk = len(_CJK.findall(text))
    n_other_non_ascii = sum(1 for ch in text if ord(ch) > 127) - n_cjk
    n_ascii = len(text) - n_cjk - n_other_non_ascii
    return int(n_ascii / 3.8 + n_cjk * 1.1 + n_other_non_ascii * 0.6) + 1
