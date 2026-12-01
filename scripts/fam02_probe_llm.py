"""fam02: ask an LLM what it knows about each of the 749 probe artists, then score the answers (fam03).

Run it on the machine that can reach the LLM, from the HW3 folder:
  smoke test (20 artists, a random mix of cold, hot and fake):
    python scripts/fam02_probe_llm.py --base-url http://localhost:8000/v1 --model meta-llama/Llama-3.1-8B-Instruct --tag llama3.1-8b-vllm --workers 16 --limit 20
  full run:
    vLLM:   python scripts/fam02_probe_llm.py --base-url http://localhost:8000/v1 --model meta-llama/Llama-3.1-8B-Instruct --tag llama3.1-8b-vllm --workers 16
    Ollama: python scripts/fam02_probe_llm.py --base-url http://localhost:11434/v1 --model llama3.1:8b-instruct-fp16 --tag llama3.1-8b-ollama
    OpenAI: python scripts/fam02_probe_llm.py --base-url https://api.openai.com/v1 --model gpt-4.1-mini-2025-04-14 --api-key-env OPENAI_API_KEY --workers 8

Each answer is appended to data/analysis/llm_familiarity/responses_<tag>.jsonl as soon as it arrives.
Running the same command again skips the artists already answered, so an interrupted run continues where it
stopped and failed calls are retried. When all artists are answered, fam03 writes
reports/llm_familiarity_<tag>.md/.json and data/analysis/llm_familiarity/scored_<tag>.parquet.
The prompt gives only the artist's name, like baseline B1: we measure what the model brings by itself.
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from famlib import extract_json  # noqa: E402
from llm_client import ChatClient, LLMError  # noqa: E402

PROMPT_VERSION = "fam-v1"
SYSTEM = ("You are a music expert. Answer only from your own memory. "
          "Never guess or make up facts; if you are not sure, say so.")
USER = """Do you know the music artist "{name}"?

If you do not recognize this specific artist, reply with {{"known": false}}.
If you do, reply with what you remember, and use null for anything you are not sure about:
{{"known": true,
 "type": "person" or "group",
 "country": country of origin,
 "begin_year": year of birth (person) or formation (group),
 "genres": [up to 3 genres],
 "releases": [up to 3 album, EP or single titles],
 "related_artists": [up to 3 band members, bands they belong to, or collaborators]}}
Reply with JSON only."""


def ask(client, p, max_tokens):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": USER.format(name=p["name"])}]
    rec = {"probe_id": p["probe_id"], "name": p["name"]}
    try:
        r = client.chat(msgs, max_tokens)
        rec.update(text=r["text"], parsed=extract_json(r["text"]), usage=r["usage"], latency_s=r["latency_s"],
                   finish_reason=r["finish_reason"], model_reported=r["model_reported"], error=None)
    except LLMError as e:
        rec.update(text=None, parsed=None, error=str(e))
    return rec


def main():
    try:  # a Windows console that cannot show a character prints '?' instead of crashing
        sys.stdout.reconfigure(errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=".", help="HW3 folder (default: current folder)")
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--api-key-env", default=None, help="name of the environment variable holding the API key")
    ap.add_argument("--tag", default=None, help="name used in output files (default: the model name)")
    ap.add_argument("--workers", type=int, default=None,
                    help="parallel requests (default 1 for Ollama, which answers one at a time; 8 otherwise)")
    ap.add_argument("--limit", type=int, default=None, help="only ask the first N artists (smoke test)")
    ap.add_argument("--max-tokens", type=int, default=400)
    ap.add_argument("--no-json-mode", action="store_true", help="do not send response_format=json_object")
    args = ap.parse_args()

    tag = args.tag or re.sub(r"[^A-Za-z0-9._-]+", "_", args.model)
    D = f"{args.root}/data/analysis/llm_familiarity"
    probes = pq.read_table(f"{D}/probe_artists.parquet", columns=["probe_id", "name"]).to_pylist()
    probes.sort(key=lambda p: hashlib.md5(f"fam-order|{p['probe_id']}".encode()).hexdigest())
    n_total = len(probes)
    if args.limit:
        probes = probes[:args.limit]
    out = f"{D}/responses_{tag}.jsonl"
    done = set()
    if os.path.exists(out):
        with open(out, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if r.get("error") is None and r.get("prompt_version") == PROMPT_VERSION:
                    done.add(r["probe_id"])
    todo = [p for p in probes if p["probe_id"] not in done]
    workers = args.workers or (1 if ":11434" in args.base_url else 8)
    client = ChatClient(args.base_url, args.model, args.api_key_env, json_mode=not args.no_json_mode)
    print(f"model {args.model} | {len(probes)} artists: {len(done)} already answered, {len(todo)} to ask | "
          f"{workers} in parallel | answers -> {out}", flush=True)

    t0, n_err = time.time(), 0
    with open(out, "a", encoding="utf-8") as f:
        def save(rec):
            rec.update(model=args.model, prompt_version=PROMPT_VERSION, time=time.strftime("%Y-%m-%dT%H:%M:%S"))
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()

        if todo:  # one call first, so a wrong address, model name or key stops the run right away
            first = ask(client, todo[0], args.max_tokens)
            save(first)
            if first["error"]:
                sys.exit(f"the first call failed, nothing else was sent:\n  {first['error']}")
            print(f"first answer ({first['latency_s']} s): {(first['text'] or '')[:300]}", flush=True)
        with ThreadPoolExecutor(workers) as ex:
            futs = [ex.submit(ask, client, p, args.max_tokens) for p in todo[1:]]
            for i, fu in enumerate(as_completed(futs), 2):
                rec = fu.result()
                save(rec)
                n_err += rec["error"] is not None
                if i % 25 == 0 or i == len(todo):
                    el = time.time() - t0
                    print(f"  {i}/{len(todo)} done, {n_err} failed, {el / 60:.1f} min so far, "
                          f"~{el / i * (len(todo) - i) / 60:.1f} min left", flush=True)
    if client.dropped:
        print(f"note: the server refused {', '.join(client.dropped)}; they were dropped for this run")
    if n_err:
        print(f"{n_err} artists failed; run the same command again to retry only those")

    import fam03_score
    fam03_score.score(args.root, tag, expected=n_total, dropped=client.dropped)


if __name__ == "__main__":
    main()
