"""Wall-clock time to score every validation question with each committed method, on this machine's CPU.

Runs the committed scripts inside a sandbox checkout with --root <sandbox>, so nothing in this checkout is written.
Each time includes loading the inputs. From the repository root, make the sandbox, run, then remove the sandbox:
  git worktree add --detach ../hw3_timing HEAD
  python -X utf8 scripts/paper/timing.py ../hw3_timing
  git worktree remove --force ../hw3_timing
Writes reports/paper/timing_val.md and checks the sandbox predictions against the committed ones.
"""
import os
import platform
import subprocess
import sys
import time

from common import ROOT, read_jsonl, write

SB = sys.argv[1]
RUNS = [
    ("B4 (item-kNN)", ["b4_cf_rank.py", "--split", "val"], "b4"),
    ("KG-only (sum of stored paths)", ["kg_only_rank.py", "--split", "val"], "kg_only"),
    ("KG match (16 features + evidence texts)", ["kg_match.py", "--split", "val"], "kg_match"),
    ("CF+KG (49 features)", ["cf_kg_ltr_rank.py", "--split", "val", "--features", "clean_kg_match"], None),
    ("CF+KG time-valid (39 features)", ["cf_kg_ltr_rank.py", "--split", "val", "--features", "clean_kg_match_no_undated"], None),
]
n_q = len(read_jsonl(f"{ROOT}/data/inputs/questions_val.jsonl"))
lines = [f"# Time to score all {n_q:,} validation questions (one run each, inputs loaded inside the time)", "",
         f"CPU: {platform.processor()} | Python {platform.python_version()}", "",
         "| method | seconds | ms per question | same top ten as committed |", "|---|---|---|---|"]
for name, args, stem in RUNS:
    if stem:   # the sandbox holds the committed file, so remove it: the comparison must read what this run writes
        os.remove(f"{SB}/outputs/predictions/{stem}_val.jsonl")
    t0 = time.perf_counter()
    r = subprocess.run([sys.executable, "-X", "utf8", os.path.join(SB, "scripts", args[0]), "--root", SB] + args[1:],
                       capture_output=True, text=True, encoding="utf-8")
    dt = time.perf_counter() - t0
    if r.returncode:
        print(r.stdout[-2000:], r.stderr[-2000:])
        sys.exit(f"{name} failed")
    same = "n/a (final model on val: pipeline check)"
    if stem:
        mine = {p["qid"]: p["ranking"] for p in read_jsonl(f"{SB}/outputs/predictions/{stem}_val.jsonl")}
        ref = {p["qid"]: p["ranking"] for p in read_jsonl(f"{ROOT}/outputs/predictions/{stem}_val.jsonl")}
        same = f"{sum(mine[q] == ref[q] for q in ref)}/{len(ref)}"
    lines.append(f"| {name} | {dt:.1f} | {1000 * dt / n_q:.1f} | {same} |")
    print(lines[-1], flush=True)
write("timing_val.md", "\n".join(lines))
