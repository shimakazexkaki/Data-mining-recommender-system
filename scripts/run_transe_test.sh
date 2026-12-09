#!/usr/bin/env bash
# run_transe_test.sh: TransE on test, once, with 6 seeds (1, 2, 3, 4, 5, 2026). Run it after scripts/run_transe.sh.
#   setting: the final one in reports/nested/transe_val.json (chosen on validation, not changed here)
#   for each seed:
#     scripts/transe_train.py --split test   trains on the test cut (ok_strict) up to the final epoch -> work/transe/
#     scripts/transe_rank.py --split test    -> outputs/predictions/transe_test.jsonl (seed 2026), transe_test_s<seed>.jsonl
#     scripts/06_evaluate.py                 -> reports/eval_transe[_s<seed>]_test.json
#   then scripts/transe_test_eval.py         -> reports/transe_test.md / .json: every seed, mean ± sd, paired comparisons
#                                               with KG-only, KG match and B4 on test
# Test is run once (README, rule 2): the script stops if reports/transe_test.md already exists. If a run stops half
# way, start it again: the seeds whose training finished are skipped.
# usage (from anywhere in the repository):
#   bash scripts/run_transe_test.sh
#   PYTHON=python3 bash scripts/run_transe_test.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-python}"
export PYTHONUNBUFFERED=1
SEEDS=(1 2 3 4 5 2026)
LOGS="work/transe/logs"
mkdir -p "$LOGS"
STAMP="$(date +%Y%m%d_%H%M%S)"

if [[ -e reports/transe_test.md ]]; then
  echo "reports/transe_test.md already exists: TransE has been run on test. Test is run only once; nothing was run." >&2
  exit 1
fi
if [[ ! -e reports/nested/transe_val.json ]]; then
  echo "reports/nested/transe_val.json is missing: run bash scripts/run_transe.sh (validation) first." >&2
  exit 1
fi
if ! "$PY" -c "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)"; then
  echo "PyTorch sees no GPU (torch.cuda.is_available() is False); nothing was run." >&2
  exit 1
fi
read -r DIM MARGIN EPOCH SCORING < <("$PY" -c "import json; f = json.load(open('reports/nested/transe_val.json', encoding='utf-8'))['final']; print(f['dim'], f['margin'], f['epoch'], f['scoring'])")
"$PY" -c "import torch; print('torch', torch.__version__, '| GPU:', torch.cuda.get_device_name(0))"
echo "final setting from validation: dim $DIM, margin $MARGIN, epoch $EPOCH, scoring $SCORING; seeds: ${SEEDS[*]}"

step() {  # step <name> <command ...>
  local name="$1"; shift
  local log="$LOGS/${STAMP}_test_${name}.log"
  local t0=$SECONDS
  echo
  echo "=== $name: $* ($(date '+%F %T'))"
  "$@" 2>&1 | tee "$log"
  local s=$((SECONDS - t0))
  echo "=== $name finished in $((s / 60)) min $((s % 60)) s (log: $log)"
}

for SEED in "${SEEDS[@]}"; do
  if [[ "$SEED" == 2026 ]]; then SFX=""; else SFX="_s$SEED"; fi
  step "train_seed$SEED" "$PY" scripts/transe_train.py --split test --dim "$DIM" --margin "$MARGIN" \
       --epochs "$EPOCH" --eval-every "$EPOCH" --seed "$SEED"
  step "rank_seed$SEED" "$PY" scripts/transe_rank.py --split test --seed "$SEED"
  step "eval_seed$SEED" "$PY" scripts/06_evaluate.py . test "outputs/predictions/transe_test$SFX.jsonl" "transe$SFX"
done
step summary "$PY" scripts/transe_test_eval.py
echo
echo "Done: reports/transe_test.md"
