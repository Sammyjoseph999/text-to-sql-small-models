"""Score saved BIRD runs a second time with BIRD's own rule (sets of rows).
Writes results/bird_rule.csv. Usage: PYTHONPATH=. python scripts/rescore_bird.py"""

import json
from pathlib import Path

import pandas as pd

from sqlbench.bird import database_path, load_questions
from sqlbench.execute import run, same_set
from sqlbench.harness import gold_rows

ROOT = Path(__file__).resolve().parents[1]
MINI = ROOT / "data" / "bird" / "minidev" / "MINIDEV"
FILES = {"bird": ROOT / "data" / "bird" / "mini_dev_sqlite.jsonl", "bird2024": MINI / "mini_dev_sqlite.json"}

if __name__ == "__main__":
    out = []
    for name, path in FILES.items():
        qs = {q["qid"]: q for q in load_questions(path)}
        gold = {}
        for f in sorted((ROOT / "results").glob(f"part_*/*_{name}.jsonl")):
            for r in map(json.loads, f.read_text().splitlines()):
                q = qs[r["qid"]]
                db = database_path(MINI / "dev_databases", q["db_id"])
                if r["qid"] not in gold:
                    gold[r["qid"]] = gold_rows(q["gold_sql"], db)
                ok = r["error"] is None and same_set(run(r["sql"], db).rows, gold[r["qid"]])
                out.append({"part": f.parent.name, "model": f.stem[: -len(name) - 1], "set": name, "qid": r["qid"],
                            "correct": r["correct"], "correct_bird_rule": ok})
    df = pd.DataFrame(out)
    df.to_csv(ROOT / "results" / "bird_rule.csv", index=False)
    print(df.groupby(["set", "part", "model"])[["correct", "correct_bird_rule"]].agg(["sum", "mean"]).round(3).to_string())
