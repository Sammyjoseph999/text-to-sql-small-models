#!/usr/bin/env bash
# Part B: test the tuned 1.5B model on every question set. Resumes if interrupted.
# Usage: scripts/run_part_b.sh MODEL_DIR ADAPTER_DIR [python]
set -euo pipefail
PY="${3:-python}"
export PYTHONPATH=.
for s in bird2024 worldbank bird; do
  "$PY" scripts/run_part_a.py "$1" qwen-coder-1.5b-lora --adapter "$2" --out part_b --only "$s"
done
"$PY" scripts/run_part_a.py "$1" qwen-coder-1.5b-lora --adapter "$2" --out part_b --only worldbank --full-tables-up-to 20
"$PY" scripts/rescore_bird.py
