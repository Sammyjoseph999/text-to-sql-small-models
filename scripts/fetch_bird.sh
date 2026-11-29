#!/usr/bin/env bash
# BIRD mini-dev (CC BY-SA 4.0): 2026 questions from Hugging Face, SQLite databases from BIRD's official zip (801 MB).
set -euo pipefail
mkdir -p data/bird && cd data/bird
curl -sL -o mini_dev_sqlite.jsonl https://huggingface.co/datasets/birdsql/bird_mini_dev/resolve/main/data/mini_dev_sqlite.jsonl
curl -sL -o minidev.zip https://bird-bench.oss-cn-beijing.aliyuncs.com/minidev.zip
unzip -q -o minidev.zip && rm minidev.zip
