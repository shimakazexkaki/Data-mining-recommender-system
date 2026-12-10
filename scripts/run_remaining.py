"""run_remaining: run everything that is left before the report, in order, from one terminal command (12/10).

  1. nested         scripts/nested/run_all.py: every item of README 3.6 (finished models are read from the cache)
  2. dated val      scripts/kg_match_dated.py --split val, then its validation scores (06_evaluate, eval_subset)
     learners       scripts/nested/n9_rankers.py: LambdaRank vs binary LightGBM vs logistic regression (validation)
     evidence       scripts/paper/dated_evidence.py: links-only evidence for the time-valid CF+KG's top ten on test, its
                    coverage and faithfulness audit (an analysis of a frozen method's test predictions, agreed on 12/09)
     timing         scripts/paper/timing_extra.py: time to score validation with the time-valid KG match and TransE
                    (reads no answers, writes only reports/paper/timing_extra_val.md)
     E1 same ranker scripts/nested/n10_same_ranker.py: KG-only's evidence vs. KG match's evidence with one LambdaRank,
                    5-fold on validation (12/10 reviewer R2: a comparison that changes only the evidence)
     E2 override    scripts/paper/path_override.py: strong KG paths overriding the time-valid CF+KG (Section 8's first
                    fix), the rule chosen by nested 5-fold CV on validation (12/10 reviewer R1)
  -- registration gate: the test steps run only when README 3.7 and 3.8 are committed (headings without "草稿") and
     README.md, scripts/kg_match_dated.py and scripts/seeds_test.py have no uncommitted changes --
  3. dated test     scripts/kg_match_dated.py --split test --registered, 06_evaluate, eval_subset against KG-only,
                    B4 and the original KG match (README 3.7)
  (  seeds check    scripts/seeds_test.py --check: a small run that writes nothing and reads no test answers, before
                    the gate, so problems show up before the registration is committed)
     paper tables   scripts/paper/slices.py test (Table 5 with the time-valid KG match column) and scripts/paper/cases.py
                    (Table 6's ranks): analyses of the frozen test predictions, after step 3
     E3 loss case   scripts/paper/loss_cases.py: every method's full rank of the case answers, and a case where the
                    time-valid CF+KG loses to CF, picked by a rule fixed in the code (frozen test predictions and
                    models, no new test run; 12/10 reviewer R2)
  4. seeds          scripts/seeds_test.py --registered (README 3.8)
TransE's training is not here (GPU server: scripts/run_transe.sh), only its scoring time (timing_extra.py).

A step whose output already exists is skipped, so after a stop (or after committing README 3.7 / 3.8) the same command
continues where it stopped. The nested step is retried twice when it fails (a crash inside LightGBM has happened once;
the cache keeps what was finished). Each step's output is shown and saved in work/run_logs/.

usage (repository root, the Python that has the packages, e.g. in the VS Code terminal with .venv active):
  python -X utf8 scripts/run_remaining.py              # everything that is left
  python -X utf8 scripts/run_remaining.py --dry-run    # only show each step and whether it is done
  python -X utf8 scripts/run_remaining.py --until-val  # stop before the test steps
  python -X utf8 scripts/run_remaining.py --no-nested  # skip step 1 (e.g. while it runs in another terminal)
  python -X utf8 scripts/run_remaining.py --only E1 E2 E3   # only the steps whose name starts with these (the three
                                                            # analyses added after the 12/10 reviews)
A fresh git checkout gives files the time of the checkout, not of their run, so a "newer than" check (steps 2 and the
timing) can look undone after a pull and rerun; --dry-run shows it first, and --only runs just the steps named.
"""
import argparse
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable
NESTED = ["b4_val", "hub_val", "kg_only_val", "hybrid_val", "kg_match_val", "kg_match_dated_val"] + \
         [f"cf_kg_{v}_val" for v in ("clean", "full", "clean_kg_match", "clean_kg_match_no_undated")]
REGISTERED_CODE = ["README.md", "scripts/kg_match_dated.py", "scripts/seeds_test.py"]


def p(*parts):
    return os.path.join(ROOT, *parts)


def exists(*paths):
    return all(os.path.exists(p(x)) for x in paths)


def newer(a, b):
    """a exists and is not older than b"""
    return os.path.exists(p(a)) and (not os.path.exists(p(b)) or os.path.getmtime(p(a)) >= os.path.getmtime(p(b)))


def subset(split, other):
    return [PY, "-X", "utf8", "scripts/eval_subset.py", ".", split, f"outputs/predictions/kg_match_dated_{split}.jsonl",
            "kg_match_dated", "--compare", f"outputs/predictions/{other}_{split}.jsonl"]


def subset_out(split, other):
    return f"reports/eval_subset_kg_match_dated_{split}_vs_{other}_{split}.json"


def steps(args):
    """(name, command, done() -> bool, needs registration, retries)"""
    s = []
    if not args.no_nested:
        s.append(("nested CV (README 3.6)", [PY, "-X", "utf8", "scripts/nested/run_all.py"],
                  lambda: exists(*[f"reports/nested/{x}.json" for x in NESTED]), False, 2))
    s += [("KG match time-valid: validation (README 3.7)", [PY, "-X", "utf8", "scripts/kg_match_dated.py", "--split", "val"],
           lambda: newer("outputs/predictions/kg_match_dated_val.jsonl", "reports/nested/kg_match_dated_val.json"), False, 0),
          ("evaluate KG match time-valid: validation",
           [PY, "-X", "utf8", "scripts/06_evaluate.py", ".", "val", "outputs/predictions/kg_match_dated_val.jsonl", "kg_match_dated"],
           lambda: newer("reports/eval_kg_match_dated_val.json", "outputs/predictions/kg_match_dated_val.jsonl"), False, 0)]
    for other in ("kg_only", "kg_match"):
        s.append((f"compare on validation: KG match time-valid vs {other}", subset("val", other),
                  lambda other=other: newer(subset_out("val", other), "outputs/predictions/kg_match_dated_val.jsonl"), False, 0))
    s.append(("why LambdaRank: three learners on validation", [PY, "-X", "utf8", "scripts/nested/n9_rankers.py"],
              lambda: exists("reports/nested/rankers_val.json"), False, 0))
    s.append(("evidence with time stamps only for the time-valid CF+KG (frozen test predictions)",
              [PY, "-X", "utf8", "scripts/paper/dated_evidence.py"],
              lambda: exists("reports/paper/dated_evidence_test.json"), False, 0))
    s.append(("time to score: KG match time-valid and TransE (validation, no answers)",
              [PY, "-X", "utf8", "scripts/paper/timing_extra.py"],
              lambda: newer("reports/paper/timing_extra_val.md", "outputs/predictions/kg_match_dated_val.jsonl"), False, 0))
    s.append(("E1: KG-only's vs KG match's evidence with the same ranker (validation)",
              [PY, "-X", "utf8", "scripts/nested/n10_same_ranker.py"],
              lambda: exists("reports/nested/same_ranker_val.json"), False, 0))
    s.append(("E2: strong paths overriding the time-valid CF+KG, nested choice (validation)",
              [PY, "-X", "utf8", "scripts/paper/path_override.py"],
              lambda: exists("reports/paper/path_override_val.json"), False, 0))
    s.append(("6 seeds: check run, writes nothing, reads no test answers (README 3.8)",
              [PY, "-X", "utf8", "scripts/seeds_test.py", "--check"],
              lambda: exists("reports/seeds_test.json") or os.path.exists(p("work", "run_logs", "seeds_check.ok")), False, 0))
    s += [("KG match time-valid: TEST, once (README 3.7)",
           [PY, "-X", "utf8", "scripts/kg_match_dated.py", "--split", "test", "--registered"],
           lambda: exists("outputs/predictions/kg_match_dated_test.jsonl"), True, 0),
          ("evaluate KG match time-valid: test",
           [PY, "-X", "utf8", "scripts/06_evaluate.py", ".", "test", "outputs/predictions/kg_match_dated_test.jsonl", "kg_match_dated"],
           lambda: exists("reports/eval_kg_match_dated_test.json"), True, 0)]
    for other in ("kg_only", "b4", "kg_match"):
        s.append((f"compare on test: KG match time-valid vs {other}", subset("test", other),
                  lambda other=other: exists(subset_out("test", other)), True, 0))
    dated_test = "outputs/predictions/kg_match_dated_test.jsonl"
    s += [("paper Table 5: test slices with the time-valid KG match", [PY, "-X", "utf8", "scripts/paper/slices.py", "test"],
           lambda: exists(dated_test) and newer("reports/paper/slices_test.md", dated_test), True, 0),
          ("paper Table 6: ranks of the case questions", [PY, "-X", "utf8", "scripts/paper/cases.py"],
           lambda: exists(dated_test) and newer("reports/paper/cases_test.md", dated_test), True, 0),
          ("E3: full ranks of the case answers and a case CF+KG loses (frozen test predictions)",
           [PY, "-X", "utf8", "scripts/paper/loss_cases.py"],
           lambda: exists("reports/paper/loss_cases_test.json"), False, 0)]
    s += [("6 seeds: TEST, once (README 3.8)", [PY, "-X", "utf8", "scripts/seeds_test.py", "--registered"],
           lambda: exists("reports/seeds_test.json"), True, 0)]
    return s


def git(*a):
    r = subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    return r.returncode, r.stdout


def registration():
    """[] when README 3.7 / 3.8 and the test scripts are committed as they are now, else what is missing"""
    code, _ = git("rev-parse", "--is-inside-work-tree")
    if code != 0:
        return ["git does not work here (is this the repository?)"]
    problems = []
    code, readme = git("show", "HEAD:README.md")
    for sec in ("### 3.7", "### 3.8"):
        heads = [line for line in readme.splitlines() if line.startswith(sec)]
        if not heads:
            problems.append(f"the committed README.md has no section {sec[4:]}")
        elif "草稿" in heads[0]:
            problems.append(f"section {sec[4:]} is still marked 草稿 (draft) in the committed README.md")
    for f in REGISTERED_CODE:
        if git("ls-files", "--error-unmatch", f)[0] != 0:
            problems.append(f"{f} is not committed")
        elif git("diff", "--quiet", "HEAD", "--", f)[0] != 0:
            problems.append(f"{f} has uncommitted changes")
    return problems


def run(name, cmd, log_dir, retries):
    for attempt in range(retries + 1):
        log = os.path.join(log_dir, f"{time.strftime('%Y%m%d_%H%M%S')}_{name.split(':')[0].split(' (')[0].replace(' ', '_')}.log")
        print(f"\n==> {name}" + (f" (retry {attempt})" if attempt else "") + f"\n    {' '.join(cmd[1:])}\n    log: "
              f"{os.path.relpath(log, ROOT)}", flush=True)
        t = time.time()
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
        with open(log, "w", encoding="utf-8") as f:
            proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, text=True,
                                    encoding="utf-8", errors="replace", bufsize=1)
            for line in proc.stdout:
                sys.stdout.write(line)
                f.write(line)
            proc.wait()
        print(f"    {'done' if proc.returncode == 0 else f'FAILED (exit code {proc.returncode})'} in "
              f"{(time.time() - t) / 60:.1f} min", flush=True)
        if proc.returncode == 0:
            return True
    return False


def summary():
    print("\n==================== RESULTS SO FAR ====================")
    for split in ("val", "test"):
        f = p(f"reports/eval_kg_match_dated_{split}.json")
        if os.path.exists(f):
            r = json.load(open(f, encoding="utf-8"))
            print(f"KG match time-valid, {split}: HR@10 {r['HR@10']:.4f}  NDCG@10 {r['NDCG@10']:.4f}")
        for other in ("kg_only", "b4", "kg_match"):
            f = p(subset_out(split, other))
            if os.path.exists(f):
                c = json.load(open(f, encoding="utf-8"))["compare"]
                print(f"  vs {other:9} HR@10 {c['HR@10_diff']:+.4f} {c['HR@10_diff_ci95']}   "
                      f"NDCG@10 {c['NDCG@10_diff']:+.4f} {c['NDCG@10_diff_ci95']}")
    f = p("reports/nested/same_ranker_val.json")
    if os.path.exists(f):
        c = json.load(open(f, encoding="utf-8"))["comparisons"]["KG match - paths"]
        print(f"E1 same ranker, KG match - paths (validation): HR@10 {c['HR@10_diff']:+.4f} {c['HR@10_diff_ci95']}")
    f = p("reports/paper/path_override_val.json")
    if os.path.exists(f):
        n = json.load(open(f, encoding="utf-8"))["nested"]
        print(f"E2 path override, nested - time-valid CF+KG (validation): HR@10 {n['HR@10_minus_base']:+.4f} {n['HR@10_ci95']}")
    f = p("reports/paper/loss_cases_test.json")
    if os.path.exists(f):
        d = json.load(open(f, encoding="utf-8"))
        print(f"E3 loss case: {d['picked']} (of {d['lost']} answers CF has and the time-valid CF+KG misses)")
    for f, label in (("reports/nested", "nested CV reports"), ("reports/seeds_test.md", "6 seeds"),
                     ("reports/paper/timing_extra_val.md", "time to score (time-valid KG match, TransE)"),
                     ("reports/paper/slices_test.md", "test slices"), ("reports/paper/cases_test.md", "case table"),
                     ("reports/nested/same_ranker_val.md", "E1 same ranker"),
                     ("reports/paper/path_override_val.md", "E2 path override"),
                     ("reports/paper/loss_cases_test.md", "E3 loss case and full ranks")):
        if os.path.exists(p(f)):
            print(f"{label}: {f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="show the steps and whether each is done; run nothing")
    ap.add_argument("--until-val", action="store_true", help="stop before the test steps")
    ap.add_argument("--no-nested", action="store_true", help="skip the nested cross-validation step")
    ap.add_argument("--only", nargs="+", metavar="PREFIX", help="run only the steps whose name starts with one of these, "
                    "e.g. --only E1 E2 E3")
    args = ap.parse_args()
    try:
        import importlib
        for m in ("duckdb", "lightgbm", "numpy", "pyarrow"):
            importlib.import_module(m)
    except ImportError as e:
        sys.exit(f"missing package: {e}. Run: python -m pip install -r requirements.txt")
    todo = steps(args)
    if args.only:
        todo = [t for t in todo if any(t[0].startswith(x) for x in args.only)]
        if not todo:
            sys.exit(f"no step name starts with {args.only}")
    problems = registration()
    print(f"python: {PY}")
    print("registration (README 3.7 / 3.8 committed): " + ("OK" if not problems else "NOT YET: " + "; ".join(problems)))
    for name, _, done, reg, _ in todo:
        state = "done" if done() else ("waits for registration" if reg and problems else "to run")
        print(f"  [{state:22}] {name}")
    if args.dry_run:
        return
    log_dir = p("work", "run_logs")
    os.makedirs(log_dir, exist_ok=True)
    t0 = time.time()
    for name, cmd, done, reg, retries in todo:
        if done():
            continue
        if reg and (args.until_val or problems):
            summary()
            if args.until_val:
                print("\nstopped before the test steps (--until-val).")
            else:
                print("\nThe validation part is done. Before the test steps, commit README 3.7 and 3.8 (remove 草稿 from the "
                      "two headings once the team agrees) together with scripts/kg_match_dated.py and scripts/seeds_test.py, "
                      "then run this command again. Missing: " + "; ".join(problems))
            return
        if not run(name, cmd, log_dir, retries):
            summary()
            sys.exit(f"\nstopped: '{name}' failed (see its log). Fix it and run the same command again.")
        if "--check" in cmd:
            open(os.path.join(log_dir, "seeds_check.ok"), "w").close()
    summary()
    print(f"\nall steps done ({(time.time() - t0) / 60:.1f} min this run). Commit the new reports/ and outputs/predictions/ files.")


if __name__ == "__main__":
    main()
