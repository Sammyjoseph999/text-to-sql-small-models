"""Summaries of harness results: accuracy with intervals, the retry's effect, error types."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return float(c - h), float(c + h)


def load_runs(folder: str | Path) -> pd.DataFrame:
    """One row per (model, question set, question), from files named MODEL_SET.jsonl."""
    rows = []
    for f in sorted(Path(folder).glob("*.jsonl")):
        model, qset = f.stem.rsplit("_", 1)
        for line in f.read_text().splitlines():
            rows.append({"model": model, "set": qset, **json.loads(line)})
    return pd.DataFrame(rows)


def error_type(error: str | None, correct: bool) -> str:
    if correct:
        return "correct"
    if not isinstance(error, str) or not error:   # None, or NaN once loaded into pandas
        return "ran, wrong result"
    e = error.lower()
    if "timed out" in e:
        return "timeout"
    if "no such column" in e or "not found" in e and "column" in e or "referenced column" in e:
        return "unknown column"
    if "no such table" in e or "table with name" in e or "catalog error" in e:
        return "unknown table"
    if "syntax" in e or "parser" in e:
        return "syntax error"
    if "only a single select" in e:
        return "not a single SELECT"
    return "other database error"


def accuracy_table(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (model, qset), g in df.groupby(["model", "set"]):
        n = len(g)
        for label, col in (("no retry", "correct_before_retry"), ("with retry", "correct")):
            k = int(g[col].sum())
            lo, hi = wilson(k, n)
            out.append({"model": model, "set": qset, "condition": label, "questions": n, "correct": k,
                        "accuracy": k / n, "low": lo, "high": hi})
    return pd.DataFrame(out)


def uses_backticks(sql: str) -> bool:
    return "`" in sql


def paired(df: pd.DataFrame, qset: str, new: str, old: str, col: str = "correct") -> dict:
    """Same questions, two models: how many `new` gains and loses against `old`, with McNemar's
    exact test. Repeated questions (BIRD's 2024 file lists two of them twice) count once."""
    p = (df[df.set == qset].drop_duplicates(["model", "qid"])
         .pivot(index="qid", columns="model", values=col)[[new, old]].dropna().astype(bool))
    gained, lost = int((p[new] & ~p[old]).sum()), int((~p[new] & p[old]).sum())
    pval = binomtest(gained, gained + lost).pvalue if gained + lost else 1.0
    return {"set": qset, "new": new, "old": old, "questions": len(p), "gained": gained, "lost": lost, "p": pval}
