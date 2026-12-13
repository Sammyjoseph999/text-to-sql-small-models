"""Part C: one zip to upload to Google Drive for the Colab notebook. It holds this package, part B's
adapter in PEFT format, and the small BIRD training databases with their questions.
Usage: PYTHONPATH=. python scripts/build_grpo_bundle.py TOKENIZER_DIR [--max-mb 20] [--max-tokens 2048]"""

import argparse
import json
import zipfile
from collections import Counter
from pathlib import Path

from transformers import AutoTokenizer

from sqlbench.bird import database_path
from sqlbench.convert import mlx_to_peft
from sqlbench.execute import run
from sqlbench.prompt import messages, schema_text
from sqlbench.training import hold_out_databases, load_training

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "data" / "bird" / "train"

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("tokenizer")
    ap.add_argument("--max-mb", type=float, default=20)
    ap.add_argument("--max-tokens", type=int, default=2048)
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    questions = load_training(TRAIN / "train_filtered.jsonl")
    held = hold_out_databases(questions)          # the same databases part B held out
    db_of = lambda d: database_path(TRAIN / "train_databases", d)
    kept, why, schemas = [], Counter(), {}
    for q in questions:
        db = db_of(q["db_id"])
        if db.stat().st_size > args.max_mb * 1e6:
            why["database too large"] += 1
            continue
        res = run(q["gold_sql"], db, timeout=2)    # the reward runs each gold query once, so keep quick ones
        if res.error or not res.rows or all(v is None for r in res.rows for v in r):
            why["query fails, is slow or returns nothing"] += 1
            continue
        schemas.setdefault(q["db_id"], schema_text(db, max_cell=100))
        prompt = messages(q["question"], schemas[q["db_id"]], "SQLite", q["evidence"])
        text = tok.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True)
        if len(tok.encode(text)) > args.max_tokens:
            why["prompt too long"] += 1
            continue
        split = "valid" if q["db_id"] in held else "train"
        why[f"kept: {split}"] += 1
        kept.append({**q, "split": split, "prompt": prompt})
    adapter = ROOT / "adapters" / "qwen-coder-1.5b-bird-peft"
    mlx_to_peft(ROOT / "adapters" / "qwen-coder-1.5b-bird-best", adapter, "Qwen/Qwen2.5-Coder-1.5B-Instruct")
    out = ROOT / "data" / "grpo_bundle.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("grpo_questions.jsonl", "".join(json.dumps(k) + "\n" for k in kept))
        for d in sorted({k["db_id"] for k in kept}):
            z.write(db_of(d), f"databases/{d}/{d}.sqlite")
        for f in sorted((ROOT / "sqlbench").glob("*.py")):
            z.write(f, f"sqlbench/{f.name}")
        for f in sorted(adapter.iterdir()):
            z.write(f, f"part_b_adapter/{f.name}")
    print(dict(why), len({k["db_id"] for k in kept}), "databases,", round(out.stat().st_size / 1e6), "MB")
