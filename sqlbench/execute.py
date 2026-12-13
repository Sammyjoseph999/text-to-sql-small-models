"""Run SQL safely and compare results the way execution-accuracy benchmarks do."""

from __future__ import annotations

import math
import re
import sqlite3
import threading
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import duckdb


@dataclass
class Result:
    rows: list[tuple] | None
    error: str | None = None


def _readonly(sql: str) -> bool:
    """Only single SELECT / WITH statements are run."""
    body = re.sub(r"--[^\n]*|/\*.*?\*/", " ", sql, flags=re.S).strip().rstrip(";").strip()
    return bool(re.match(r"(?is)^(select|with)\b", body)) and ";" not in body


def run(sql: str, db: str | Path, timeout: float = 30.0, max_rows: int = 10_000) -> Result:
    """Execute `sql` read-only against a DuckDB (.duckdb) or SQLite (.sqlite) file."""
    if not _readonly(sql):
        return Result(None, "only a single SELECT statement is allowed")
    db = str(db)
    out: dict = {}

    def target():
        try:
            if db.endswith(".duckdb"):
                con = duckdb.connect(db, read_only=True)
                out["con"] = con
                out["rows"] = con.execute(sql).fetchmany(max_rows)
            else:
                con = sqlite3.connect(f"file:{db}?mode=ro", uri=True, check_same_thread=False)
                out["con"] = con
                out["rows"] = con.execute(sql).fetchmany(max_rows)
            con.close()
        except Exception as e:  # any database error is reported back, not raised
            out["error"] = f"{type(e).__name__}: {e}".splitlines()[0][:300]

    t = threading.Thread(target=target, daemon=True)
    t.start()
    t.join(timeout)
    if t.is_alive():
        con = out.get("con")
        if con is not None:
            try:
                con.interrupt()
            except Exception:
                pass
        return Result(None, f"timed out after {timeout:.0f} s")
    if "error" in out:
        return Result(None, out["error"])
    return Result([tuple(r) for r in out["rows"]])


def _norm(v, digits: int):
    if isinstance(v, float):
        if math.isnan(v):
            return "nan"
        return round(v, digits)
    return v


def same_result(predicted: list[tuple] | None, gold: list[tuple], digits: int = 4) -> bool:
    """Equal as multisets of rows, with floats rounded to `digits` (BIRD compares sets; a
    multiset is slightly stricter and catches duplicated rows). Row order is ignored."""
    if predicted is None:
        return False
    norm = lambda rows: Counter(tuple(_norm(v, digits) for v in r) for r in rows)
    return norm(predicted) == norm(gold)


def same_set(predicted: list[tuple] | None, gold: list[tuple]) -> bool:
    """BIRD's published rule: equal as sets of rows, so duplicates are ignored and floats must
    match exactly. Kept beside `same_result` so scores can be compared with published ones."""
    return predicted is not None and set(predicted) == set(gold)
