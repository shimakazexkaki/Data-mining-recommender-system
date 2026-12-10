"""run_all: run the nested cross-validation of README 3.6 (experiment 16) step by step, then print a summary.

Steps, in this order (the cheap ones first; cf_kg needs the results of the steps before it):
  b4              item 1      scripts/nested/n1_b4.py                    ~2-3 min
  kg_only         items 2, 3  scripts/nested/n2_kg_only.py               ~5 min
  hybrid          item 7      scripts/nested/n7_hybrid.py                ~1 min
  kg_match        item 4      scripts/nested/n4_kg_match.py              ~1-2 h
  kg_match_dated  item 5      scripts/nested/n4_kg_match.py --dated      ~1 h
  cf_kg           item 6      scripts/nested/n6_cf_kg.py                 ~2-3 h
Each step's output is shown and also saved in work/nested_logs/. The run stops at the first step that fails; run it
again and the finished models are read back from work/nested_cache/.

usage (from the repository root, e.g. in the VS Code terminal):
  python -X utf8 scripts/nested/run_all.py                       # everything
  python -X utf8 scripts/nested/run_all.py --quick               # tiny grids, only to check that everything runs
  python -X utf8 scripts/nested/run_all.py --steps b4 kg_only hybrid
  python -X utf8 scripts/nested/run_all.py --steps cf_kg --versions clean_kg_match_no_undated
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
STEPS = {"b4": ["n1_b4.py"], "kg_only": ["n2_kg_only.py"], "hybrid": ["n7_hybrid.py"],
         "kg_match": ["n4_kg_match.py"], "kg_match_dated": ["n4_kg_match.py", "--dated"], "cf_kg": ["n6_cf_kg.py"]}
REPORTS = {"b4": ["b4_val.json"], "kg_only": ["hub_val.json", "kg_only_val.json"], "kg_match": ["kg_match_val.json"],
           "kg_match_dated": ["kg_match_dated_val.json"]}


def run(step, args, log_dir):
    cmd = [sys.executable, "-X", "utf8", os.path.join(HERE, STEPS[step][0]), *STEPS[step][1:]]
    if args.quick:
        cmd.append("--quick")
    if step == "cf_kg":
        if args.versions:
            cmd += ["--versions", *args.versions]
        if args.fixed_upstream:
            cmd.append("--fixed-upstream")
    log = os.path.join(log_dir, f"{time.strftime('%Y%m%d_%H%M%S')}_{step}{'_quick' if args.quick else ''}.log")
    print(f"\n==> {step}: {' '.join(cmd[1:])}\n    log: {os.path.relpath(log, ROOT)}", flush=True)
    t = time.time()
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    with open(log, "w", encoding="utf-8") as f:
        p = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env,
                             text=True, encoding="utf-8", errors="replace", bufsize=1)
        for line in p.stdout:
            sys.stdout.write(line)
            f.write(line)
        p.wait()
    print(f"    {step}: {'done' if p.returncode == 0 else f'FAILED (exit code {p.returncode})'} in "
          f"{(time.time() - t) / 60:.1f} min", flush=True)
    return p.returncode


def summary(quick):
    d = os.path.join(ROOT, "reports", "nested", "quick" if quick else "")
    rows = []

    def load(name):
        p = os.path.join(d, name)
        return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None

    for name, label in (("b4_val.json", "1 B4"), ("hub_val.json", "2 hub thresholds"), ("kg_only_val.json", "3 KG-only"),
                        ("kg_match_val.json", "4 KG match"), ("kg_match_dated_val.json", "5 KG match time-valid")):
        r = load(name)
        if r:
            diff = r["nested_minus_current"]
            rows.append((label, r["nested"]["HR@10"], r["current_same_questions"]["HR@10"], diff["HR@10_diff"],
                         diff["HR@10_diff_ci95"]))
    for v in ("clean", "full", "clean_kg_match", "clean_kg_match_no_undated"):
        r = load(f"cf_kg_{v}_val.json")
        if r:
            diff = r["nested_minus_current"]
            rows.append((f"6 CF+KG {v}", r["nested"]["HR@10"], r["current_same_questions"]["HR@10"], diff["HR@10_diff"],
                         diff["HR@10_diff_ci95"]))
    h = load("hybrid_val.json")
    print("\n==================== SUMMARY (validation HR@10) ====================")
    print(f"{'item':34} {'nested':>8} {'current':>8} {'nested - current [95% CI]':>30}")
    for label, n, c, dd, ci in rows:
        print(f"{label:34} {n:8.4f} {c:8.4f} {dd:+11.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}]")
    if h:
        print("\n7 formula hybrids, nested, vs B4 (HR@10):")
        for m, r in h["methods"].items():
            dd = r["nested_minus_B4"]
            print(f"  {m:30} {r['nested']['HR@10']:8.4f} {dd['HR@10_diff']:+11.4f} {dd['HR@10_diff_ci95']}")
    print(f"\nreports: {os.path.relpath(d, ROOT)}/*.md")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", nargs="+", choices=list(STEPS), default=list(STEPS))
    ap.add_argument("--quick", action="store_true", help="tiny grids, only to check that everything runs")
    ap.add_argument("--versions", nargs="+", help="cf_kg only: which CF+KG versions (default all four)")
    ap.add_argument("--fixed-upstream", action="store_true", help="cf_kg only: keep the upstream settings at their current values")
    args = ap.parse_args()
    log_dir = os.path.join(ROOT, "work", "nested_logs")
    os.makedirs(log_dir, exist_ok=True)
    try:
        import importlib
        importlib.import_module("duckdb")
        import lightgbm
        print(f"python {sys.version.split()[0]} ({sys.executable}), lightgbm {lightgbm.__version__}")
        if lightgbm.__version__ != "4.7.0":
            print("note: the committed models were trained with lightgbm 4.7.0 (README experiment 12)")
    except ImportError as e:
        sys.exit(f"missing package: {e}. Run: python -m pip install -r requirements.txt")
    t0 = time.time()
    steps = [s for s in STEPS if s in args.steps]
    for s in steps:
        if run(s, args, log_dir) != 0:
            summary(args.quick)
            sys.exit(f"stopped: step {s} failed (see its log). Fix it and run again; finished models are cached.")
    summary(args.quick)
    print(f"total {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
