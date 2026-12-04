"""b3_build_wiki: B3 data processing. Ask the LLM to write a short wiki-style profile for every candidate artist.

This is the "LLM Wiki" alternative to the KG: the same raw MusicBrainz facts the main method sees (type, area,
birth / formation year, genres, main labels, related artists from the strict KG) are compiled by the LLM into a
short natural-language page, which may also add what the LLM knows (and may hallucinate). The page does NOT know
the user: unlike the main method's paths, it says nothing about how the artist connects to what the user plays.

Reads only data/inputs/. Writes data/processed/wiki_<tag>.jsonl, one line per artist:
  {artist, name, facts_sha1, profile, usage, latency_s, error, prompt_version, model}
Running the same command again skips artists that already have a profile built from the same facts and prompt,
so an interrupted run continues where it stopped and failed calls are retried.

Which artists: all candidates of the selected questions. Use the same --limit as the llm_rank.py runs, so the wiki
covers exactly those questions (--limit 1000 on val = about 1000 x 100 candidates, fewer after de-duplication).

usage:
  python scripts/b3_build_wiki.py --splits val --limit 1000 --dry-run
  python scripts/b3_build_wiki.py --splits val --limit 1000 \
      --base-url http://localhost:8000/v1 --model meta-llama/Llama-3.1-8B-Instruct --workers 32
  then: python scripts/llm_rank.py --method b3 --split val --limit 1000 --base-url ... --model ...
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rank_data as rd  # noqa: E402
from famlib import extract_json  # noqa: E402
from llm_client import ChatClient, LLMError  # noqa: E402

PROMPT_VERSION = "wiki-v1"
SYSTEM = "You write short, factual encyclopedia entries about music artists."
USER_TEMPLATE = """Write a short profile of the music artist "{name}" for a music encyclopedia: 2-3 sentences, at most 60 words, in English.
Facts from MusicBrainz (may be incomplete):
{facts}
Describe who the artist is and what their music is like. You may add what you reliably know about this artist, but do not invent facts. If you know nothing beyond the facts above, only restate them.
Reply with JSON only: {{"profile": "..."}}"""


def facts_lines(a, neigh):
    L = []
    t = (a.get("type") or "").lower()
    if t:
        L.append(f"- type: {t}")
    if a.get("area"):
        L.append(f"- area: {a['area']}")
    if a.get("begin_year"):
        L.append(f"- {'born' if t == 'person' else 'formed' if t in ('group', 'orchestra', 'choir') else 'begin'}: "
                 f"{a['begin_year']}")
    if a.get("genres"):
        L.append("- genres: " + ", ".join(a["genres"][:5]))
    if a.get("labels"):
        L.append("- main labels: " + ", ".join(a["labels"][:3]))
    if neigh:
        L.append("- related artists: " + "; ".join(f"{ph} {nm}" for ph, nm in neigh))
    return L or ["- (no facts available)"]


def main():
    try:
        sys.stdout.reconfigure(errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=".")
    ap.add_argument("--splits", default="val", help="comma list, e.g. val or val,test")
    ap.add_argument("--limit", type=int, default=None, help="same meaning as in llm_rank.py (per split)")
    ap.add_argument("--base-url")
    ap.add_argument("--model")
    ap.add_argument("--api-key-env", default=None)
    ap.add_argument("--tag", default=None, help="name of the wiki file (default: derived from --model)")
    ap.add_argument("--workers", type=int, default=None, help="parallel requests (default 1 for Ollama, 32 otherwise)")
    ap.add_argument("--max-tokens", type=int, default=200)
    ap.add_argument("--neighbors", type=int, default=8, help="related artists given as facts")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if not args.dry_run and not (args.base_url and args.model):
        ap.error("--base-url and --model are required unless --dry-run")
    tag = args.tag or (re.sub(r"[^A-Za-z0-9._-]+", "_", args.model) if args.model else "dry_run")

    R = args.root
    artists = []
    for sp in args.splits.split(","):
        for q in rd.select_questions(rd.load_questions(R, sp.strip()), args.limit):
            artists.extend(q["candidates"])
    artists = list(dict.fromkeys(artists))
    attrs = rd.load_attrs(R, artists, "test")   # one profile serves both splits (README section 7, known issue 4)
    neigh = rd.load_neighbors(R, artists, args.neighbors)

    prompts, shas = {}, {}
    for a in artists:
        at = attrs.get(a, {})
        name = at.get("name") or "(name unknown)"
        facts = facts_lines(at, neigh.get(a, []))
        prompts[a] = (name, [{"role": "system", "content": SYSTEM},
                             {"role": "user", "content": USER_TEMPLATE.format(name=name, facts="\n".join(facts))}])
        shas[a] = hashlib.sha1(json.dumps([PROMPT_VERSION, prompts[a][1]], ensure_ascii=False).encode()).hexdigest()[:16]
    approx = [rd.approx_tokens(m[0]["content"] + m[1]["content"]) for _, m in prompts.values()]
    print(f"{len(artists)} artists | approx. prompt tokens: mean {sum(approx) / max(1, len(approx)):.0f}, "
          f"total {sum(approx):,} | answers up to {args.max_tokens} tokens each", flush=True)

    os.makedirs(f"{R}/data/processed", exist_ok=True)
    out = rd.wiki_path(R, tag)
    if args.dry_run:
        a0 = artists[0]
        print("example prompt:\n" + prompts[a0][1][1]["content"])
        return

    done = set()
    if os.path.exists(out):
        with open(out, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if r.get("error") is None and r.get("profile") and r.get("facts_sha1") == shas.get(r.get("artist")):
                    done.add(r["artist"])
    todo = [a for a in artists if a not in done]
    workers = args.workers or (1 if ":11434" in args.base_url else 32)
    client = ChatClient(args.base_url, args.model, args.api_key_env)
    print(f"{len(done)} already written, {len(todo)} to write, {workers} in parallel -> {out}", flush=True)

    def ask(a):
        name, msgs = prompts[a]
        rec = dict(artist=a, name=name, facts_sha1=shas[a], prompt_version=PROMPT_VERSION, model=args.model)
        try:
            r = client.chat(msgs, max_tokens=args.max_tokens)
            d = extract_json(r["text"]) or {}
            prof = d.get("profile") if isinstance(d.get("profile"), str) else None
            if prof is None and r["text"] and not r["text"].lstrip().startswith("{"):
                prof = r["text"].strip()  # plain text answer: keep it
            rec.update(profile=(prof or "").strip() or None, usage=r["usage"], latency_s=r["latency_s"],
                       finish_reason=r["finish_reason"],
                       error=None if prof else f"no profile in answer: {(r['text'] or '')[:200]}")
        except LLMError as e:
            rec.update(profile=None, error=str(e))
        return rec

    t0, n_err = time.time(), 0
    with open(out, "a", encoding="utf-8") as f:
        def save(rec):
            rec["time"] = time.strftime("%Y-%m-%dT%H:%M:%S")
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()

        if todo:
            first = ask(todo[0])
            save(first)
            n_err += first["error"] is not None
            if first["error"] and "no profile" not in first["error"]:
                sys.exit(f"the first call failed, nothing else was sent:\n  {first['error']}")
            print(f"first profile ({first.get('latency_s')} s): {first.get('profile')}", flush=True)
        with ThreadPoolExecutor(workers) as ex:
            futs = [ex.submit(ask, a) for a in todo[1:]]
            for i, fu in enumerate(as_completed(futs), 2):
                rec = fu.result()
                save(rec)
                n_err += rec["error"] is not None
                if i % 500 == 0 or i == len(todo):
                    el = time.time() - t0
                    print(f"  {i}/{len(todo)} done, {n_err} failed, {el / 60:.1f} min so far, "
                          f"~{el / i * (len(todo) - i) / 60:.1f} min left", flush=True)
    if n_err:
        print(f"{n_err} artists failed; run the same command again to retry only those")
    print(f"wiki -> {out}")


if __name__ == "__main__":
    main()
