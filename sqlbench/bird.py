"""BIRD mini-dev (SQLite): questions and database paths."""

from __future__ import annotations

import json
from pathlib import Path


def load_questions(path: str | Path) -> list[dict]:
    """Reads both releases: the 2024 file is one JSON list, the 2026 file is JSON lines."""
    text = Path(path).read_text()
    records = json.loads(text) if text.lstrip().startswith("[") else [json.loads(l) for l in text.splitlines()]
    return [{"qid": f"bird-{q['question_id']}", "db_id": q["db_id"], "question": q["question"],
             "evidence": q.get("evidence", ""), "gold_sql": q["SQL"], "difficulty": q["difficulty"]} for q in records]


def database_path(root: str | Path, db_id: str) -> Path:
    """`root` is the folder holding one sub-folder per database (BIRD's dev_databases)."""
    return Path(root) / db_id / f"{db_id}.sqlite"
