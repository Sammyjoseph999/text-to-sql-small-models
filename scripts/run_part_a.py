"""Part A: both models on BIRD mini-dev (SQLite) and the World Bank questions, each answer
with one fix-the-error retry recorded separately, so one pass gives both conditions.
Usage: python scripts/run_part_a.py MODEL_DIR NAME [--limit N]"""

import argparse
import json
from pathlib import Path

from sqlbench.bird import database_path, load_questions
from sqlbench.harness import answer, to_record
from sqlbench.local_model import MLXChat
from sqlbench.prompt import schema_text

ROOT = Path(__file__).resolve().parents[1]
BIRD_DB = ROOT / "data" / "bird" / "minidev" / "MINIDEV" / "dev_databases"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("name")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--adapter", help="folder with LoRA weights from mlx_lm lora")
    ap.add_argument("--out", default="part_a", help="sub-folder of results/")
    ap.add_argument("--only", choices=["worldbank", "bird", "bird2024"])
    ap.add_argument("--full-tables-up-to", type=int, default=0,
                    help="list lookup tables with at most this many rows in full (0 = 3 example rows each)")
    args = ap.parse_args()
    chat = MLXChat(args.model_dir, adapter=args.adapter)
    out_dir = ROOT / "results" / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    sets = {
        "worldbank": ([json.loads(l) for l in (ROOT / "data" / "wb_questions.jsonl").read_text().splitlines()],
                      lambda q: ROOT / "data" / "worldbank.duckdb", "DuckDB"),
        "bird": (load_questions(ROOT / "data" / "bird" / "mini_dev_sqlite.jsonl"),
                 lambda q: database_path(BIRD_DB, q["db_id"]), "SQLite"),
    }
    if args.only == "bird2024":   # the original release, to compare this harness with published scores
        sets["bird2024"] = (load_questions(BIRD_DB.parent / "mini_dev_sqlite.json"),
                            lambda q: database_path(BIRD_DB, q["db_id"]), "SQLite")
    for set_name, (questions, db_of, dialect) in sets.items():
        if args.only and set_name != args.only:
            continue
        questions = questions[: args.limit] if args.limit else questions
        suffix = f"-full{args.full_tables_up_to}" if args.full_tables_up_to else ""
        path = out_dir / f"{args.name}_{set_name}{suffix}.jsonl"
        done = {json.loads(l)["qid"] for l in path.read_text().splitlines()} if path.exists() else set()
        schemas = {}
        with path.open("a") as f:
            for i, q in enumerate(questions):
                if q["qid"] in done:
                    continue
                db = db_of(q)
                schemas.setdefault(str(db), schema_text(db, full_tables_up_to=args.full_tables_up_to))
                rec = to_record(answer(q, db, schemas[str(db)], dialect, chat, retry=True))
                rec["difficulty"] = q.get("difficulty")
                f.write(json.dumps(rec) + "\n")
                f.flush()
                if i % 25 == 0:
                    print(args.name, set_name, i, flush=True)


if __name__ == "__main__":
    main()
