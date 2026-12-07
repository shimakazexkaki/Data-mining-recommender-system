"""llm_rank: the LLM recommenders B1, B2, B3, the main method, the attributes-only ablation, and the KG match method.

Every method uses the SAME prompt template, the SAME 100 candidates in the SAME (shuffled) order, the same list of
liked artists, the same LLM settings (llm_client.py) and the same output parsing. The only thing that changes is the
information printed after each candidate's name:

  b1     name only                                          (what the LLM knows by itself)
  b2     name + MusicBrainz genres                          (coarse tags; ~35% of cold artists have any)
  b3     name + a short LLM-written profile (wiki page)     (built first with b3_build_wiki.py)
  attrs  name + type, area, start year, genres, top labels  (ablation: the main method without paths)
  main   attrs + up to 3 KG paths from kg_paths_<split>.parquet (candidate -> ... -> an artist the user plays)
  match  type, area, year and genres with how typical each is for THIS listener, the candidate's strongest links to
         artists the listener plays, and what the artists around it are like. Written by kg_match.py, see below.

Optional changes to the main method's prompt (all off by default; --hint and --order kg were chosen on validation):
  --hint        adds a short paragraph on how to use the paths (connected candidates are more likely; 1-step,
                member and collaboration paths are stronger than record-label paths)
  --order kg    lists the candidates by KG path score (sum of their path scores, as in kg_only_rank.py), strongest
                first; candidates without a path follow in the question's own random order. IDs C001.. follow
                this order, and the predictions are mapped back to MBIDs.
  --shortlist N shows only N of the 100 candidates: the N with the highest KG path score, ties broken by
                md5(candidate || qid) exactly as in kg_only_rank.py, so the LLM sees KG-only's top N. With --order kg
                they are listed in that same order (C001-C010 = KG-only's top 10); without it, in the question's own
                random order. Candidates outside the N are never shown and never predicted.
  --cot         structured chain of thought. Before the ranking, the answer must list every candidate that has a
                path, with the strongest kind of path it has ("1 step", "via artist" or "via label") and the artist
                that path ends at: {"evidence": [...], "ranking": [...]}. Only "ranking" is scored; the evidence is
                kept in the run file for analysis. The answer is longer, so --max-tokens defaults to 2000 (not 700).
  --path-strength  starts every path with a tag saying how strong that kind of link is, e.g.
                "path (very strong, x24): A --[member of]--> B", and adds a short legend. xN = in data from other
                listeners, a candidate linked this way was about N times as likely as an average candidate to be the
                artist they started playing. The numbers (EDGE_GROUPS below) come from kg07_edge_strength.py, measured
                on the validation questions OUTSIDE the 1000-question dev subset.
  Without --name the output name becomes main_hint, main_kgorder or main_hint_kgorder, plus _strength with
  --path-strength, _top<N> with --shortlist and _cot with --cot (e.g. main_hint_kgorder_strength_top30_cot).

--method match (run python scripts/kg_match.py --split <split> first):
  It shows only the best --shortlist N candidates of kg_match.py (default 30, at most 40) and adds a short profile of what
  stands out in the listener's taste. Validation uses kg_match.py's out-of-fold ranking.
  --order kg    lists them best first (C001-C010 = kg_match.py's own top 10) and prints each one's estimated chance.
                Without it they come in the question's own random order, without the chance.
  --anchor      with --order kg: tells the LLM to start from C001-C010 and to replace at most 3 of them, and holds it
                to that: further picks from below C010 are dropped and C001-C010 fill the free places (without a reason).
                The run file keeps the LLM's own picks.
  --no-facts    ablation: the same candidates in the same order, without the facts, the links and the listener's profile.
  Output names: match_top30, match_kgorder_top30, match_kgorder_top30_anchor, ..._nofacts.

Reads only data/inputs/ (and data/processed/ for the B3 wiki and kg_match). Never reads data/answer_key/ or data/analysis/.

Outputs (NAME = --name, default = the method; SPLIT = val | test):
  outputs/llm_runs/NAME_SPLIT.jsonl          one record per LLM call (raw answer, usage, parse result). Appended as answers
                                             arrive; running the same command again skips questions already answered
                                             with the same prompt BY THE SAME --model, so an interrupted run continues
                                             where it stopped and another model's answers are never reused.
  With a --model other than the project's Llama (LLAMA below), the default NAME also gets the model name, e.g.
  main_hint_kgorder_gpt-4.1-mini-2025-04-14, so runs of different models never share files. --reasoning-effort adds
  _effort-LEVEL, and answers given with another reasoning effort are never reused either.
  outputs/predictions/NAME_SPLIT.jsonl       {qid, ranking[10 MBIDs], reasons[10]} for 06_evaluate.py / eval_subset.py
  reports/llm_run_NAME_SPLIT.json            prompt / completion tokens, latency, parse failures, filled slots

Parsing and filling rules (identical for every method):
  - the answer should be {"ranking": [{"id": "C017", "reason": "..."}, ...]}; ids may also be written 17, "17", "C17"
  - ids that are not on the list and repeated ids are dropped; at most 10 picks are kept
  - if the JSON cannot be read, ids written as C### in the text are used in the order they appear
  - if fewer than 10 valid picks remain, the list is filled with the remaining candidates in the order they were shown
    (the shown order is the question's own random shuffle), and the filled slots get an empty reason
  - with --cot, ids are taken only from "ranking", never from "evidence"; if the JSON cannot be read, only the text
    after the word "ranking" is searched for C### ids

usage:
  dry run (no LLM; prints prompt-length estimates and saves an example prompt):
    python scripts/llm_rank.py --method main --split val --limit 1000 --dry-run
  run (vLLM):
    python scripts/llm_rank.py --method main --split val --limit 1000 \
        --base-url http://localhost:8000/v1 --model meta-llama/Llama-3.1-8B-Instruct --workers 16
  only KG-only's top 30 candidates (output name main_hint_kgorder_top30):
    python scripts/llm_rank.py --method main --split val --limit 1000 --hint --order kg --shortlist 30 \
        --base-url http://localhost:8000/v1 --model meta-llama/Llama-3.1-8B-Instruct
  the same with the structured chain of thought (output name main_hint_kgorder_top30_cot):
    python scripts/llm_rank.py --method main --split val --limit 1000 --hint --order kg --shortlist 30 --cot \
        --base-url http://localhost:8000/v1 --model meta-llama/Llama-3.1-8B-Instruct
  the KG match method, best candidates first, at most 3 changes to the KG's own top 10 (match_kgorder_top30_anchor):
    python scripts/llm_rank.py --method match --split val --limit 1000 --order kg --anchor \
        --base-url http://localhost:8000/v1 --model meta-llama/Llama-3.1-8B-Instruct
  B3 needs the wiki first (see b3_build_wiki.py), then add --wiki-tag <tag> (default: derived from --model).
  an OpenAI reasoning model without thinking (key in OPENAI_API_KEY; output name
  main_hint_kgorder_top30_cot_gpt-6-luna_effort-none):
    python scripts/llm_rank.py --method main --split val --limit 1000 --hint --order kg --shortlist 30 --cot \
        --base-url https://api.openai.com/v1 --model gpt-6-luna --api-key-env OPENAI_API_KEY \
        --reasoning-effort none --workers 8
    --reasoning-effort is sent only when given (vLLM and Ollama do not know it). If the server refuses it, the run
    stops instead of letting the model think. Thinking tokens are billed as output and count against --max-tokens;
    the run report shows them as reasoning_tokens (0 with "none"), and model_reported names the exact snapshot.
"""
import argparse
import hashlib
import json
import os
import re
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rank_data as rd  # noqa: E402
from famlib import extract_json  # noqa: E402
from llm_client import ChatClient, LLMError  # noqa: E402

PROMPT_VERSION = "rank-v1"
METHODS = ("b1", "b2", "b3", "attrs", "main", "match")
K = 10
MATCH_SHORTLIST, MATCH_MAX = 30, 40         # --method match: default --shortlist; kg_match.py writes evidence for the top 40
MATCH_SWAPS = 3                             # --anchor: how many of C001-C010 the LLM may replace
LLAMA = "meta-llama/Llama-3.1-8B-Instruct"  # the project's LLM: its output names carry no model tag

SYSTEM = ("You are a music recommendation assistant. You help a listener discover artists they have never "
          "listened to before.")

INFO_NOTE = {
    "b1": "",
    "b2": " After a candidate's name you may see its genres from MusicBrainz.",
    "b3": " After a candidate's name you may see a short profile of the artist.",
    "attrs": (" After a candidate's name you may see facts from MusicBrainz: type, area, birth or formation year, "
              "genres and main record labels."),
    "main": (" After a candidate's name you may see facts from MusicBrainz: type, area, birth or formation year, "
             "genres and main record labels. Some candidates also have up to 3 paths in a music knowledge graph. "
             "A path starts at the candidate and ends at an artist this listener plays (not always one of the "
             "top artists listed above), for example "
             "\"A --[has member]--> B --[member of]--> C\" means A has member B, and B is a member of C."),
    "match": " They were picked from a longer list by how well they fit this listener in a music knowledge graph.",
}
MATCH_FACTS_NOTE = (" Under a name you may see:\n"
                    "- facts: type, place, birth or formation year and genres. (xN) means about N times as common among "
                    "this listener's artists as among little-known artists in general. Above 1 fits this listener's taste, "
                    "below 1 speaks against it, and no number says nothing either way.\n"
                    "- links: how the candidate is connected to artists this listener plays; [n] = played n times in 2024. "
                    "\"has member X (member of Y [12])\" means that X is a member of the candidate and also of Y, which "
                    "the listener plays.\n"
                    "- around it: the most common genres and place of the artists connected to it or on its labels, not of "
                    "the candidate itself.\n")
MATCH_ORDER_NOTE = (" They are listed from the best fit to the weakest. \"match\" is the estimated chance that this "
                    "listener starts playing the candidate.")

HINT = (" How to use the paths: listeners usually start playing artists that are connected to artists they already "
        "play, so a candidate with a path is much more likely to be a good pick than a candidate without one. Paths "
        "with a single step, or through a band member or a collaboration, are stronger evidence than paths through a "
        "record label, and several paths are stronger than one.")
ORDER_NOTE = (" The candidates are listed from the strongest path evidence to the weakest; candidates without a path "
              "come last, in random order.")

# --path-strength: how strong each kind of KG link is. xN = in data from other listeners, a candidate linked this way
# was about N times as likely as an average candidate to be the artist they started playing (share of answers with
# such a path / share of wrong options with one). Measured by kg07_edge_strength.py on the validation questions that
# are NOT in the 1000-question dev subset, so dev results are never scored on the questions the numbers came from.
# A group seen in fewer than 10 answers keeps the number of the closest common group. First matching group wins.
EDGE_GROUPS = [  # (name, test(via, rel1, rel2), tag shown in the prompt)
    ("1 step: band membership", lambda v, a, b: v == "direct" and a == "member_of", "very strong, x24"),
    ("1 step: co-credit or collaboration",
     lambda v, a, b: v == "direct" and a in ("co_credited", "collaboration"), "strong, x9"),
    ("1 step: family or partner (too rare to measure)", lambda v, a, b: v == "direct", "medium, x3"),
    ("2 steps: both band memberships", lambda v, a, b: v == "artist" and a == b == "member_of", "strong, x10"),
    ("2 steps: both co-credits", lambda v, a, b: v == "artist" and a == b == "co_credited", "medium, x3"),
    ("2 steps: other links through an artist", lambda v, a, b: v == "artist", "medium, x4"),
    ("label: released on the same label", lambda v, a, b: v == "label" and a == b == "released_on", "weak, x2"),
    ("label: contract or ownership (signed by, founded, ...)", lambda v, a, b: v == "label", "medium, x3"),
]
STRENGTH_NOTE = (" Each path starts with a tag that says how strong that kind of link is. \"xN\" means that, in data "
                 "from other listeners, a candidate linked this way was about N times as likely as an average "
                 "candidate to be the artist they started playing: very strong (x24) = one step through a band "
                 "membership; strong (x9-10) = one step as co-credited artists or collaborators, or two steps through "
                 "band memberships; medium (x3-4) = other links through another artist, a family or partner link, or "
                 "a record-label contract; weak (x2) = released on the same record label. One very strong path "
                 "outweighs several weak ones.")


def edge_tag(via, rel1, rel2):
    for _, test, tag in EDGE_GROUPS:
        if test(via, rel1, rel2):
            return tag
    return None

USER_TEMPLATE = """These are the artists this listener played most in 2024 (number of plays in brackets):
{liked}

Below are {n} candidate artists. The listener has never listened to any of them.{note}
{candidates}

Task: choose the {k} candidates this listener is most likely to start listening to, best first.
Rules:
- Use only candidate IDs from the list above (like C001). Choose {k} different IDs.
- For each pick, give one short reason (at most 20 words).
- Base your reasons on the information in this message and on what you reliably know. Do not invent facts.
Reply with JSON only, in this format:
{{"ranking": [{{"id": "C001", "reason": "..."}}, ...]}}"""

# --cot: the same message up to the candidate list; only the task part changes (two steps, evidence before ranking).
# With JSON mode the answer is JSON from its first token, so the "thinking" is a JSON field that comes first.
USER_TEMPLATE_COT = USER_TEMPLATE.split("Task:")[0] + """Task: choose the {k} candidates this listener is most likely to start listening to, best first. Work in two steps.
Step 1, "evidence": go through the whole list from top to bottom and write one entry for every candidate that has at \
least one path (skip candidates without a path). In "best", write the strongest kind of path it has: "1 step" (the \
path goes straight from the candidate to the artist), "via artist" (two steps through another artist) or "via label" \
(two steps through a record label). In "to", write the artist that path ends at.
Step 2, "ranking": use your evidence to choose the {k} candidates, best first.
Rules:
- Use only candidate IDs from the list above (like C001). Choose {k} different IDs for "ranking".
- For each pick, give one short reason (at most 20 words).
- Base your reasons on the information in this message and on what you reliably know. Do not invent facts.
Reply with JSON only, in this format:
{{"evidence": [{{"id": "...", "best": "...", "to": "..."}}, ...], "ranking": [{{"id": "C001", "reason": "..."}}, ...]}}"""

# --method match: the same message, but reasons may only use what is printed (the reasons of the earlier runs often named
# links that do not exist), and with --anchor the LLM starts from the KG's own top 10
USER_TEMPLATE_MATCH = USER_TEMPLATE.replace(
    "- Base your reasons on the information in this message and on what you reliably know. Do not invent facts.",
    "- A reason may use only what is printed under that candidate and in the listener's profile above. Never mention a link "
    "to an artist that is not printed under that candidate. If nothing is known about a candidate, say so.")
ANCHOR = ("The list is already sorted by fit, and C001-C010 are the best starting point. Start from them in this order. "
          f"Change it only where you have a clear reason: you may replace at most {MATCH_SWAPS} of these 10 with candidates "
          "from further down, and you may move candidates up or down.\n")


# ---------------------------------------------------------------- prompt building
def cid(i):
    return f"C{i + 1:03d}"


def attr_parts(a):
    parts = []
    t = (a.get("type") or "").lower()
    head = [t] if t else []
    if a.get("area"):
        head.append(a["area"])
    if a.get("begin_year"):
        word = {"person": "born", "character": "since"}.get(t, "formed" if t in ("group", "orchestra", "choir") else "since")
        head.append(f"{word} {a['begin_year']}")
    if head:
        parts.append(", ".join(head))
    if a.get("genres"):
        parts.append("genres: " + ", ".join(a["genres"][:5]))
    if a.get("labels"):
        parts.append("labels: " + ", ".join(a["labels"][:3]))
    return parts


def truncate_words(text, n):
    w = text.split()
    return text if len(w) <= n else " ".join(w[:n]) + " ..."


def candidate_line(method, i, artist, attrs, paths, wiki, wiki_words):
    a = attrs.get(artist, {})
    name = (a.get("name") or "(name unknown)").replace("\n", " ")
    line = f"{cid(i)} | {name}"
    if method == "b2":
        if a.get("genres"):
            line += " | genres: " + ", ".join(a["genres"][:5])
    elif method == "b3":
        if artist in wiki:
            line += " | " + truncate_words(wiki[artist].replace("\n", " "), wiki_words)
    elif method in ("attrs", "main"):
        for p in attr_parts(a):
            line += " | " + p
        if method == "main":
            for t in paths[:3]:
                tag, text = t if isinstance(t, tuple) else (None, t)  # (tag, text) only with --path-strength
                line += (f"\n      path ({tag}): " if tag else "\n      path: ") + text
    elif method == "match":
        line += "".join(paths)  # written by match_lines
    return line


def match_lines(m, chance, facts):
    """--method match: what follows a candidate's name. m = its record from kg_match.py"""
    out = [f" | match {100 * m['p']:.0f}%" if m["p"] >= 0.1 else f" | match {100 * m['p']:.1f}%"] if chance else []
    if facts:
        known = [f"\n  {label}: {m[col]}" for label, col in (("facts", "own"), ("links", "links"), ("around it", "around"))
                 if m[col]]
        out += known or ["\n  nothing is known about this artist"]
    return out


def build_prompt(method, q, liked, attrs, paths, wiki, wiki_words, extra_note="", cot=False, taste="", template=None):
    liked_lines = [f"- {(attrs.get(a, {}).get('name') or '(name unknown)')} [{p}]" for a, p in liked] \
        or ["- (no artist with 5 or more plays in 2024)"]
    cands = [candidate_line(method, i, c, attrs, paths.get((q["qid"], c), []), wiki, wiki_words)
             for i, c in enumerate(q["candidates"])]
    template = template or (USER_TEMPLATE_COT if cot else USER_TEMPLATE)
    user = template.format(liked="\n".join(liked_lines) + taste, n=len(q["candidates"]), note=INFO_NOTE[method] + extra_note,
                           candidates="\n".join(cands), k=K)
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def prompt_sha(msgs):
    return hashlib.sha1(json.dumps(msgs, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:16]


# ---------------------------------------------------------------- answer parsing
_ID = re.compile(r"\s*[Cc]?\s*0*(\d{1,3})\s*")


def to_index(raw, n):
    if isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        k = raw
    elif isinstance(raw, str):
        m = _ID.fullmatch(raw) or re.match(r"\s*[Cc](\d{3})\b", raw)  # also "C017 | Name"
        if not m:
            return None
        k = int(m.group(1))
    else:
        return None
    return k - 1 if 1 <= k <= n else None


def parse_answer(text, n, cot=False):
    """-> (json_ok, picks[list of indexes], reasons[list of str]). With cot, ids never come from "evidence"."""
    d = extract_json(text)
    items = None
    if isinstance(d, dict):
        items = d.get("ranking")
        if not isinstance(items, list):
            items = next((v for k, v in d.items() if isinstance(v, list) and not (cot and k == "evidence")), None)
    picks, reasons, seen = [], [], set()
    if items is not None:
        for it in items:
            if isinstance(it, dict):
                raw = it.get("id", it.get("ID", it.get("candidate")))
                reason = it.get("reason") or ""
            else:
                raw, reason = it, ""
            k = to_index(raw, n)
            if k is None or k in seen:
                continue
            seen.add(k)
            picks.append(k)
            reasons.append(str(reason)[:400])
            if len(picks) == K:
                break
        return True, picks, reasons
    text = text or ""
    if cot:  # the ids before "ranking" belong to the evidence list, not to the picks
        at = text.rfind('"ranking"')
        text = text[at:] if at >= 0 else ""
    for m in re.finditer(r"\b[Cc](\d{3})\b", text):  # unreadable JSON: take C### ids in order
        k = int(m.group(1)) - 1
        if 0 <= k < n and k not in seen:
            seen.add(k)
            picks.append(k)
            reasons.append("")
            if len(picks) == K:
                break
    return False, picks, reasons


def parse_evidence(text):
    """--cot: the "evidence" list of the answer (kept for analysis), or None if it cannot be read."""
    d = extract_json(text)
    ev = d.get("evidence") if isinstance(d, dict) else None
    return ev[:100] if isinstance(ev, list) else None


def hold_to_anchor(picks, reasons):
    """--anchor: keep only the LLM's first MATCH_SWAPS picks from below C010 (fill then puts C001-C010 back)"""
    new = [k for k in picks if k >= K][MATCH_SWAPS:]
    kept = [(k, why) for k, why in zip(picks, reasons) if k not in new]
    return [k for k, _ in kept], [why for _, why in kept]


def fill(picks, reasons, n):
    picks, reasons = list(picks), list(reasons)
    for i in range(n):
        if len(picks) >= K:
            break
        if i not in picks:
            picks.append(i)
            reasons.append("")
    return picks, reasons


# ---------------------------------------------------------------- helpers
def count_tokens_vllm(base_url, model, msgs):
    """Exact prompt length from a vLLM server (POST /tokenize with the chat template). None if unavailable."""
    root = re.sub(r"/v1/?$", "", base_url.rstrip("/"))
    try:
        r = requests.post(f"{root}/tokenize", json={"model": model, "messages": msgs}, timeout=60)
        if r.status_code == 200:
            return r.json().get("count")
    except requests.RequestException:
        pass
    return None


def stats(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None
    xs = sorted(xs)
    return {"n": len(xs), "mean": round(statistics.mean(xs), 1), "sd": round(statistics.pstdev(xs), 1),
            "min": xs[0], "p50": xs[len(xs) // 2], "p95": xs[min(len(xs) - 1, int(len(xs) * 0.95))], "max": xs[-1]}


def main():
    try:
        sys.stdout.reconfigure(errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", required=True, choices=METHODS)
    ap.add_argument("--split", required=True, choices=["val", "test"])
    ap.add_argument("--root", default=".", help="HW3 folder (default: current folder)")
    ap.add_argument("--limit", type=int, default=None,
                    help="only the first N questions in a fixed random order (same N questions for every method)")
    ap.add_argument("--name", default=None, help="name used in output files (default: the method)")
    ap.add_argument("--base-url")
    ap.add_argument("--model")
    ap.add_argument("--api-key-env", default=None)
    ap.add_argument("--workers", type=int, default=None, help="parallel requests (default 1 for Ollama, 16 otherwise)")
    ap.add_argument("--max-tokens", type=int, default=None, help="maximum answer length (default 700; 2000 with --cot)")
    ap.add_argument("--path-suffix", default="", help="'' = strict KG paths (main), '_date' = date-filter paths")
    ap.add_argument("--wiki-tag", default=None, help="B3: which wiki file (data/processed/wiki_<tag>.jsonl)")
    ap.add_argument("--wiki-words", type=int, default=30, help="B3: keep at most this many words of each profile")
    ap.add_argument("--allow-missing-wiki", action="store_true")
    ap.add_argument("--hint", action="store_true", help="main only: add advice on how to use the paths")
    ap.add_argument("--order", default="shuffled", choices=["shuffled", "kg"],
                    help="main: 'kg' lists candidates by KG path score, strongest first; match: by kg_match.py's score")
    ap.add_argument("--shortlist", type=int, default=None, metavar="N",
                    help="main: show only KG-only's top N candidates (e.g. 30) instead of all 100; match: kg_match.py's "
                         f"top N (default {MATCH_SHORTLIST}, at most {MATCH_MAX})")
    ap.add_argument("--anchor", action="store_true",
                    help=f"match with --order kg: the LLM starts from C001-C010 and may replace at most {MATCH_SWAPS} of them")
    ap.add_argument("--no-facts", action="store_true",
                    help="match only (ablation): the same candidates and order, without facts, links and profile")
    ap.add_argument("--cot", action="store_true",
                    help="main only: structured chain of thought (list the evidence of every candidate with a path, "
                         "then rank)")
    ap.add_argument("--path-strength", action="store_true",
                    help="main only: tag every path with how strong that kind of link is (numbers from "
                         "kg07_edge_strength.py) and explain the tags")
    ap.add_argument("--reasoning-effort", default=None, metavar="LEVEL",
                    help="OpenAI reasoning models only (e.g. gpt-6-luna): how much to think before answering; "
                         "'none' = no thinking. Not sent when omitted")
    ap.add_argument("--dry-run", action="store_true", help="build prompts only; no LLM calls")
    ap.add_argument("--count-tokens", action="store_true",
                    help="with --dry-run and --base-url: exact token counts of 50 prompts from the vLLM server")
    args = ap.parse_args()
    if not args.dry_run and not (args.base_url and args.model):
        ap.error("--base-url and --model are required unless --dry-run")

    if (args.hint or args.cot or args.path_strength) and args.method != "main":
        ap.error("--hint, --cot and --path-strength only apply to --method main")
    if (args.order != "shuffled" or args.shortlist is not None) and args.method not in ("main", "match"):
        ap.error("--order kg and --shortlist only apply to --method main and match")
    if (args.anchor or args.no_facts) and args.method != "match":
        ap.error("--anchor and --no-facts only apply to --method match")
    if args.anchor and args.order != "kg":
        ap.error("--anchor needs --order kg (C001-C010 must be the best candidates)")
    if args.method == "match":
        args.shortlist = MATCH_SHORTLIST if args.shortlist is None else args.shortlist
        if args.shortlist > MATCH_MAX:
            ap.error(f"--shortlist can be at most {MATCH_MAX} with --method match")
        if not os.path.exists(rd.match_path(args.root, args.split)):
            ap.error(f"run python scripts/kg_match.py --split {args.split} first")
    if args.shortlist is not None and args.shortlist < K:
        ap.error(f"--shortlist must be at least {K}")
    if args.max_tokens is None:
        args.max_tokens = 2000 if args.cot else 700
    default_name = (args.method + ("_hint" if args.hint else "") + ("_kgorder" if args.order == "kg" else "")
                    + ("_strength" if args.path_strength else "")
                    + (f"_top{args.shortlist}" if args.shortlist else "") + ("_cot" if args.cot else "")
                    + ("_anchor" if args.anchor else "") + ("_nofacts" if args.no_facts else ""))
    if args.model and args.model != LLAMA:  # e.g. main_hint_kgorder_gpt-4.1-mini-2025-04-14
        default_name += "_" + re.sub(r"[^A-Za-z0-9._-]+", "_", args.model.split("/")[-1])
    if args.reasoning_effort:  # e.g. main_hint_kgorder_top30_cot_gpt-6-luna_effort-none
        default_name += "_effort-" + re.sub(r"[^A-Za-z0-9._-]+", "_", args.reasoning_effort)
    R, name = args.root, args.name or default_name
    t_start = time.time()
    qs = rd.select_questions(rd.load_questions(R, args.split), args.limit)
    match, taste = {}, {}
    if args.method == "match":
        match, taste = rd.load_match(R, args.split, [q["qid"] for q in qs])
    if args.shortlist:  # exactly kg_only_rank.py's top N: path score, ties broken by md5(candidate || qid)
        ps = ({k: 1 / m["rank"] for k, m in match.items()} if args.method == "match" else  # or kg_match.py's top N
              rd.load_path_scores(R, args.split, [q["qid"] for q in qs], args.path_suffix))

        def shortlist(q):
            top = sorted(q["candidates"], key=lambda c: (-ps.get((q["qid"], c), 0.0),
                                                         hashlib.md5((c + q["qid"]).encode()).hexdigest()))
            top = top[:args.shortlist]
            keep = set(top)
            return top if args.order == "kg" else [c for c in q["candidates"] if c in keep]

        qs = [dict(q, candidates=shortlist(q)) for q in qs]
    elif args.order == "kg":  # strongest KG evidence first; ties and no-path candidates keep the question's own order
        ps = rd.load_path_scores(R, args.split, [q["qid"] for q in qs], args.path_suffix)
        qs = [dict(q, candidates=sorted(q["candidates"], key=lambda c, q=q: -ps.get((q["qid"], c), 0.0)))
              for q in qs]
    extra_note = ((STRENGTH_NOTE if args.path_strength else "") + (HINT if args.hint else "")
                  + (ORDER_NOTE if args.order == "kg" else ""))
    template = None
    if args.method == "match":
        facts = not args.no_facts
        extra_note = (MATCH_ORDER_NOTE if args.order == "kg" else "") + (MATCH_FACTS_NOTE.rstrip("\n") if facts else "")
        template = USER_TEMPLATE_MATCH if facts else USER_TEMPLATE
        template = template.replace("Rules:", ANCHOR + "Rules:") if args.anchor else template
        taste = {k: "\n\nWhat stands out in everything this listener played in 2024 (share of the listening; xN = N times "
                    "as common as among little-known artists in general):\n" + t for k, t in taste.items() if facts and t}
    liked = rd.load_liked(R, [q["user_id"] for q in qs])
    need = {c for q in qs for c in q["candidates"]} | {a for v in liked.values() for a, _ in v}
    attrs = rd.load_attrs(R, need, args.split)
    paths = {}
    if args.method == "main" and args.path_strength:
        paths = {k: [(edge_tag(v, a, b), t) for t, v, a, b in lst] for k, lst in
                 rd.load_path_details(R, args.split, [q["qid"] for q in qs], args.path_suffix).items()}
    elif args.method == "main":
        paths = rd.load_paths(R, args.split, [q["qid"] for q in qs], args.path_suffix)
    elif args.method == "match":
        paths = {(q["qid"], c): match_lines(match[q["qid"], c], args.order == "kg", not args.no_facts)
                 for q in qs for c in q["candidates"]}
    wiki, wiki_tag = {}, None
    if args.method == "b3":
        wiki_tag = args.wiki_tag or (re.sub(r"[^A-Za-z0-9._-]+", "_", args.model) if args.model else None)
        if not wiki_tag:
            ap.error("B3 needs --wiki-tag (or --model, from which the tag is derived)")
        wiki = rd.load_wiki(R, wiki_tag)
        cands = {c for q in qs for c in q["candidates"]}
        missing = len(cands - wiki.keys())
        print(f"B3 wiki '{wiki_tag}': {len(cands) - missing}/{len(cands)} candidates have a profile", flush=True)
        if missing and missing > 0.01 * len(cands) and not args.allow_missing_wiki:
            sys.exit("too many candidates without a profile: run b3_build_wiki.py first with the same --limit/--split "
                     "(or pass --allow-missing-wiki)")

    prompts = {q["qid"]: build_prompt(args.method, q, liked.get(q["user_id"], []), attrs, paths, wiki, args.wiki_words,
                                      extra_note, cot=args.cot, taste=taste.get(q["qid"], ""), template=template)
               for q in qs}
    shas = {qid: prompt_sha(m) for qid, m in prompts.items()}
    approx = [rd.approx_tokens(m[0]["content"] + m[1]["content"]) for m in prompts.values()]
    print(f"{name} | {args.split} | {len(qs)} questions | approx. prompt tokens {stats(approx)}", flush=True)

    os.makedirs(f"{R}/outputs/llm_runs", exist_ok=True)
    os.makedirs(f"{R}/outputs/predictions", exist_ok=True)
    os.makedirs(f"{R}/reports", exist_ok=True)
    if args.dry_run:
        ex = f"{R}/outputs/llm_runs/{name}_{args.split}.example_prompt.txt"
        first = prompts[qs[0]["qid"]]
        with open(ex, "w", encoding="utf-8") as f:
            f.write(f"### qid {qs[0]['qid']}\n### SYSTEM\n{first[0]['content']}\n### USER\n{first[1]['content']}\n")
        print(f"example prompt -> {ex}")
        if args.count_tokens and args.base_url and args.model:
            counts = [count_tokens_vllm(args.base_url, args.model, prompts[q["qid"]]) for q in qs[:50]]
            print(f"exact prompt tokens (first 50, from the server): {stats(counts)}")
        return

    out_runs = f"{R}/outputs/llm_runs/{name}_{args.split}.jsonl"

    def setup(model, effort):
        return model + (f" (reasoning effort {effort})" if effort else "")

    mine = setup(args.model, args.reasoning_effort)
    done, others = {}, set()
    if os.path.exists(out_runs):
        with open(out_runs, encoding="utf-8", errors="replace") as f:  # a half-written line must not stop the run
            for line in f:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                theirs = setup(r.get("model") or args.model, r.get("reasoning_effort"))
                if theirs != mine:
                    others.add(theirs)
                elif r.get("error") is None and r.get("prompt_sha1") == shas.get(r.get("qid")):
                    done[r["qid"]] = r
    if others:  # never mix two models (or reasoning efforts) in one run file, and never reuse another one's answer
        sys.exit(f"{out_runs} already holds answers from {sorted(others)}, not from {mine}. Use another --name "
                 f"(without --name, other models and reasoning efforts get their own name automatically).")
    todo = [q for q in qs if q["qid"] not in done]
    workers = args.workers or (1 if ":11434" in args.base_url else 16)
    client = ChatClient(args.base_url, args.model, args.api_key_env, reasoning_effort=args.reasoning_effort)
    print(f"{len(done)} already answered, {len(todo)} to ask, {workers} in parallel -> {out_runs}", flush=True)

    def ask(q):
        msgs = prompts[q["qid"]]
        rec = dict(qid=q["qid"], name=name, method=args.method, split=args.split, prompt_version=PROMPT_VERSION,
                   prompt_sha1=shas[q["qid"]], model=args.model, approx_prompt_tokens=rd.approx_tokens(
                       msgs[0]["content"] + msgs[1]["content"]))
        if args.reasoning_effort:
            rec["reasoning_effort"] = args.reasoning_effort
        try:
            r = client.chat(msgs, max_tokens=args.max_tokens)
            ok, picks, reasons = parse_answer(r["text"], len(q["candidates"]), cot=args.cot)
            rec.update(text=r["text"], usage=r["usage"], latency_s=r["latency_s"], finish_reason=r["finish_reason"],
                       model_reported=r["model_reported"], error=None, json_ok=ok, n_valid=len(picks),
                       picks=picks, picked=[q["candidates"][i] for i in picks], reasons=reasons)
            if args.cot:
                rec["evidence"] = parse_evidence(r["text"])
            if client.dropped:  # kept per answer, so the report still shows it after the run is resumed
                rec["server_refused"] = list(client.dropped)
        except LLMError as e:
            rec.update(text=None, error=str(e))
        return rec

    t0, n_err = time.time(), 0
    with open(out_runs, "a", encoding="utf-8") as f:
        def save(rec):
            rec["time"] = time.strftime("%Y-%m-%dT%H:%M:%S")
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if rec["error"] is None:
                done[rec["qid"]] = rec

        if todo:  # one call first, so a wrong address or model name stops the run right away
            first = ask(todo[0])
            save(first)
            if first["error"]:
                sys.exit(f"the first call failed, nothing else was sent:\n  {first['error']}")
            print(f"first answer ({first['latency_s']} s, {first['n_valid']} valid ids): "
                  f"{(first['text'] or '')[:300]}", flush=True)
        with ThreadPoolExecutor(workers) as ex:
            futs = [ex.submit(ask, q) for q in todo[1:]]
            for i, fu in enumerate(as_completed(futs), 2):
                rec = fu.result()
                save(rec)
                n_err += rec["error"] is not None
                if i % 50 == 0 or i == len(todo):
                    el = time.time() - t0
                    print(f"  {i}/{len(todo)} done, {n_err} failed, {el / 60:.1f} min so far, "
                          f"~{el / i * (len(todo) - i) / 60:.1f} min left", flush=True)

    # predictions (only questions with a successful answer for the current prompt)
    pred_path = f"{R}/outputs/predictions/{name}_{args.split}.jsonl"
    n_pred, n_filled_q, n_filled_slots, n_held = 0, 0, 0, 0
    with open(pred_path, "w", encoding="utf-8") as f:
        for q in qs:
            r = done.get(q["qid"])
            if r is None:
                continue
            picks, reasons = hold_to_anchor(r["picks"], r["reasons"]) if args.anchor else (r["picks"], r["reasons"])
            n_held += len(picks) < r["n_valid"]
            n_filled_slots += K - len(picks)
            n_filled_q += len(picks) < K
            picks, reasons = fill(picks, reasons, len(q["candidates"]))
            f.write(json.dumps({"qid": q["qid"], "ranking": [q["candidates"][i] for i in picks],
                                "reasons": reasons}, ensure_ascii=False) + "\n")
            n_pred += 1

    recs = [done[q["qid"]] for q in qs if q["qid"] in done]
    usage = [r.get("usage") or {} for r in recs]
    thinking = stats([(u.get("completion_tokens_details") or {}).get("reasoning_tokens") for u in usage])
    summary = {
        "name": name, "method": args.method, "split": args.split, "model": args.model,
        "model_reported": sorted({r["model_reported"] for r in recs if r.get("model_reported")}),
        "prompt_version": PROMPT_VERSION, "limit": args.limit, "questions": len(qs), "answered": n_pred,
        "missing": len(qs) - n_pred,
        "prompt_tokens": stats([u.get("prompt_tokens") for u in usage]),
        "completion_tokens": stats([u.get("completion_tokens") for u in usage]),
        "reasoning_tokens": thinking,  # thinking tokens (OpenAI reasoning models); already inside completion_tokens
        "approx_prompt_tokens": stats(approx),
        "latency_s": stats([r.get("latency_s") for r in recs]),
        "json_unreadable": sum(not r["json_ok"] for r in recs),
        "cut_off_by_max_tokens": sum(r.get("finish_reason") == "length" for r in recs),
        "cot_evidence_unreadable": sum(r.get("evidence") is None for r in recs) if args.cot else None,
        "questions_with_filled_slots": n_filled_q, "filled_slots": n_filled_slots,
        "questions_over_the_swap_limit": n_held if args.anchor else None,
        "settings": {"path_suffix": args.path_suffix, "wiki_tag": wiki_tag, "wiki_words": args.wiki_words,
                     "hint": args.hint, "order": args.order, "shortlist": args.shortlist, "cot": args.cot,
                     "max_tokens": args.max_tokens, "liked_top_k": rd.LIKED_TOP_K,
                     "reasoning_effort": args.reasoning_effort, "path_strength": args.path_strength,
                     "anchor": args.anchor, "facts": args.method == "match" and not args.no_facts},
        "wall_time_min_this_run": round((time.time() - t_start) / 60, 1),
        "server_refused": sorted(set(client.dropped) | {p for r in recs for p in r.get("server_refused") or []}),
    }
    with open(f"{R}/reports/llm_run_{name}_{args.split}.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1, ensure_ascii=False)
    print(json.dumps({k: summary[k] for k in ("answered", "missing", "json_unreadable", "questions_with_filled_slots",
                                              "prompt_tokens")}, ensure_ascii=False))
    if thinking and thinking["max"] > 0:
        print(f"the model thought before answering: {thinking['mean']} tokens per answer on average (max "
              f"{thinking['max']}), billed as output" + (" -- although --reasoning-effort none was sent"
                                                          if args.reasoning_effort == "none" else ""))
    if summary["server_refused"]:
        print(f"the server refused {summary['server_refused']}; they were dropped (see the run report)")
    print(f"predictions -> {pred_path}")
    if summary["missing"]:
        print(f"{summary['missing']} questions have no answer yet; run the same command again to retry only those")
    scorer = "eval_subset.py" if args.limit else "06_evaluate.py"
    print(f"score it: python scripts/{scorer} . {args.split} {pred_path} {name}")


if __name__ == "__main__":
    main()
