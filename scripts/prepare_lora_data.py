"""Part B: write data/lora/{train,valid}.jsonl for `mlx_lm lora`.
Usage: PYTHONPATH=. python scripts/prepare_lora_data.py MODEL_DIR TRAIN_DATABASES_DIR [--max-tokens N]"""

import argparse
import json
from pathlib import Path

from mlx_lm.utils import load_tokenizer

from sqlbench.bird import database_path
from sqlbench.prompt import schema_text
from sqlbench.training import build, load_training

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("databases")
    ap.add_argument("--max-tokens", type=int, default=4096)
    args = ap.parse_args()
    tok = load_tokenizer(Path(args.model_dir))
    qs = load_training(ROOT / "data" / "bird" / "train" / "train_filtered.jsonl")
    data, why = build(qs, lambda q: database_path(args.databases, q["db_id"]),
                      lambda db: schema_text(db, max_cell=100),
                      lambda m: len(tok.encode(tok.apply_chat_template(m, tokenize=False))), args.max_tokens)
    out = ROOT / "data" / "lora"
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in data.items():
        (out / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(dict(why), {k: len(v) for k, v in data.items()})
