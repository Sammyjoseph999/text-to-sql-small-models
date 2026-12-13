#!/usr/bin/env bash
# Part B: LoRA fine-tune with mlx-lm. Usage: scripts/train_lora.sh MODEL_DIR [python]
# The checkpoint used for testing is the saved one with the lowest validation loss (validation
# databases are never in the training set); test questions play no part in the choice.
set -euo pipefail
PY="${2:-python}"
mkdir -p results/part_b
"$PY" -m mlx_lm lora -c lora_config.yaml --model "$1" 2>&1 | tee results/part_b/train_log.txt
