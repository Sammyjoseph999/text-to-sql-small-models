"""Fine-tuning examples from BIRD's filtered training set, in the same prompt format the model
is tested with. Validation databases are held out whole, so validation measures transfer to
databases the model has not seen, as the benchmark does."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import numpy as np

from .execute import run
from .prompt import messages


def load_training(path: str | Path) -> list[dict]:
    rows = [json.loads(l) for l in Path(path).read_text().splitlines()]
    return [{"qid": f"train-{i}", "db_id": r["db_id"], "question": r["question"],
             "evidence": r.get("evidence") or "", "gold_sql": r["SQL"].strip().rstrip(";").strip()}
            for i, r in enumerate(rows)]


def hold_out_databases(questions: list[dict], share: float = 0.08, seed: int = 0) -> set[str]:
    """Databases set aside for validation: random order, taken until they hold `share` of questions."""
    counts = Counter(q["db_id"] for q in questions)
    held, n = set(), 0
    for db in np.random.default_rng(seed).permutation(sorted(counts)):
        if n >= share * len(questions):
            break
        held.add(str(db))
        n += counts[db]
    return held


def chat_example(q: dict, schema: str, dialect: str = "SQLite") -> dict:
    return {"messages": messages(q["question"], schema, dialect, q["evidence"])
            + [{"role": "assistant", "content": f"```sql\n{q['gold_sql']}\n```"}]}


def build(questions: list[dict], db_of: Callable, schema_of: Callable, count_tokens: Callable,
          max_tokens: int, timeout: float = 20.0) -> tuple[dict[str, list[dict]], Counter]:
    """Keeps examples whose query runs, returns rows and fits in `max_tokens`. Returns the
    train and valid lists and a count of why examples were dropped."""
    held, out, why, schemas = hold_out_databases(questions), {"train": [], "valid": []}, Counter(), {}
    for q in questions:
        db = db_of(q)
        res = run(q["gold_sql"], db, timeout=timeout)
        if res.error:
            why["query fails"] += 1
        elif not res.rows:
            why["query returns nothing"] += 1
        else:
            if q["db_id"] not in schemas:
                schemas[q["db_id"]] = schema_of(db)
            ex = chat_example(q, schemas[q["db_id"]])
            if count_tokens(ex["messages"]) > max_tokens:
                why["too long"] += 1
            else:
                why["kept"] += 1
                out["valid" if q["db_id"] in held else "train"].append(ex)
    return out, why
