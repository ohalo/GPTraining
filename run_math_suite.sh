#!/bin/bash
# Re-run the five arithmetic experiments and archive the raw stdout.
set -euo pipefail
cd "$(dirname "$0")"
PY=".venv/bin/python"
mkdir -p results
export PYTORCH_ENABLE_MPS_FALLBACK=1
run_one() {
  local name="$1" script="$2" out="results/${1}.log"
  echo "Running ${name} ..."
  { echo "# command: .venv/bin/python ${script}"; echo "# started: $(date -Iseconds)"; "$PY" -u "$script"; } > "$out" 2>&1
  echo "  done: ${name} (exit ${?})"
}
run_one math_01_rote math_test.py
run_one math_02_column math_cot.py
run_one math_03_unary math_unary.py
run_one math_04_counting_first math_count.py
run_one math_05_successor_chain math_succ.py
echo "ALL DONE"