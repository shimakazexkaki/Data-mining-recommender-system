#!/usr/bin/env bash
# run_transe.sh: TransE on validation from start to end (README 3.6, item 8).
#   1. scripts/transe_train.py --split val --grid   trains the 4 settings, scores every 10 epochs -> work/transe/
#   2. scripts/nested/n8_transe.py                  nested 5-fold selection -> reports/nested/transe_val.md / .json
#   3. scripts/transe_rank.py --split val           the final setting -> outputs/predictions/transe_val.jsonl
# Stops at the first step that fails; each step's output is also saved in work/transe/logs/. Run it again after a
# stop: step 1 skips the settings that are already finished.
# usage (from anywhere in the repository):
#   bash scripts/run_transe.sh                     # everything (needs a GPU)
#   bash scripts/run_transe.sh --quick             # 2 epochs, 5% of the triples, 200 questions: only checks that it runs
#   PYTHON=python3 bash scripts/run_transe.sh      # another Python
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-python}"
export PYTHONUNBUFFERED=1
QUICK=""
if [[ "${1:-}" == "--quick" ]]; then QUICK="--quick"; fi
LOGS="work/transe/logs"
mkdir -p "$LOGS"
STAMP="$(date +%Y%m%d_%H%M%S)"

if [[ -z "$QUICK" ]] && ! "$PY" -c "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)"; then
  echo "PyTorch sees no GPU (torch.cuda.is_available() is False); on the CPU this takes days, so nothing was run." >&2
  echo "Check with: $PY -c 'import torch; print(torch.__version__, torch.cuda.is_available())'" >&2
  exit 1
fi
"$PY" -c "import torch; print('torch', torch.__version__, '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"

step() {  # step <name> <command ...>
  local name="$1"; shift
  local log="$LOGS/${STAMP}_${name}.log"
  local t0=$SECONDS
  echo
  echo "=== $name: $* ($(date '+%F %T'))"
  "$@" 2>&1 | tee "$log"
  local s=$((SECONDS - t0))
  echo "=== $name finished in $((s / 60)) min $((s % 60)) s (log: $log)"
}

step train "$PY" scripts/transe_train.py --split val --grid $QUICK
step nested "$PY" -X utf8 scripts/nested/n8_transe.py $QUICK
if [[ -z "$QUICK" ]]; then
  step rank "$PY" scripts/transe_rank.py --split val
  echo
  echo "Done: reports/nested/transe_val.md and outputs/predictions/transe_val.jsonl"
else
  echo
  echo "Quick check done: reports/nested/quick/transe_val.md (transe_rank.py is skipped in quick mode)"
fi
