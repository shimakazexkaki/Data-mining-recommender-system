"""Run the paper analyses in order and write their results to reports/paper/ (see scripts/paper/README.md).

Needs data/processed/kg_match_val.parquet and kg_match_test.parquet. Build them first with
python -X utf8 scripts/kg_match.py --split val and --split test, about 2 minutes each. The first run takes about 12 minutes on a laptop CPU. work/paper_cache/ keeps B4's
ranks, the hits of the 62 B4 settings and the out-of-fold CF+KG scores, so later runs are faster.
timing.py and timing_extra.py are not included: they measure time (timing.py also needs a sandbox checkout, see its docstring).
Usage, from the repository root: python -X utf8 scripts/paper/run_all.py
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
STEPS = [["slices.py", "val"], ["slices.py", "test"], ["val_extra.py"], ["pool.py"], ["paths_allk.py"],
         ["faithfulness.py"], ["faithfulness.py", "CF+KG"], ["test_extra.py"], ["cases.py"], ["path_override.py"],
         ["loss_cases.py"]]

for split in ("val", "test"):
    if not os.path.exists(os.path.join(ROOT, "data", "processed", f"kg_match_{split}.parquet")):
        sys.exit(f"data/processed/kg_match_{split}.parquet is missing. Run python -X utf8 scripts/kg_match.py --split {split} first.")
for step in STEPS:
    print("==", " ".join(step), flush=True)
    subprocess.run([sys.executable, "-X", "utf8", os.path.join(HERE, step[0])] + step[1:], check=True)
