#!/usr/bin/env bash
# BIRD mini-dev (CC BY-SA 4.0): 2026 questions from Hugging Face, SQLite databases from BIRD's official zip (801 MB).
set -euo pipefail
mkdir -p data/bird && cd data/bird
curl -sL -o mini_dev_sqlite.jsonl https://huggingface.co/datasets/birdsql/bird_mini_dev/resolve/main/data/mini_dev_sqlite.jsonl
curl -sL -o minidev.zip https://bird-bench.oss-cn-beijing.aliyuncs.com/minidev.zip
unzip -q -o minidev.zip && rm minidev.zip

# Part B's training data, only with: scripts/fetch_bird.sh train
# Questions: birdsql/bird23-train-filtered (CC BY-SA 4.0). Databases: BIRD's train.zip, 8.9 GB (about 30 GB unpacked).
if [ "${1:-}" = "train" ]; then
  mkdir -p train && cd train
  curl -sL -o train_filtered.jsonl https://huggingface.co/datasets/birdsql/bird23-train-filtered/resolve/main/data/train-00000-of-00001.jsonl
  curl -L -C - --retry 10 -o train.zip https://bird-bench.oss-cn-beijing.aliyuncs.com/train.zip
  unzip -q -o train.zip && rm train.zip
  # the zip holds the databases as a second zip
  find . -name train_databases.zip -exec unzip -q -o {} -d . \;
fi
