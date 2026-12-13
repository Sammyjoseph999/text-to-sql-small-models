"""Execution-accuracy harness: generate SQL, run it, optionally retry once with the error,
compare with the gold result."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import asdict, dataclass

from .execute import run, same_result
from .prompt import extract_sql, messages, retry_messages


@dataclass
class Attempt:
    qid: str
    db_id: str
    sql: str
    error: str | None
    correct: bool
    retried: bool
    correct_before_retry: bool
    seconds: float
    prompt_tokens: int
    completion_tokens: int
    first_sql: str = ""          # the query before any retry
    first_error: str | None = None


def gold_rows(gold_sql: str, db, timeout: float = 600.0) -> list[tuple]:
    """Gold queries get a long limit: one in BIRD's 2024 release needs over a minute."""
    r = run(gold_sql, db, timeout=timeout)
    if r.error:
        raise ValueError(f"gold SQL fails: {r.error}")
    return r.rows


def answer(question: dict, db, schema: str, dialect: str, generate: Callable, retry: bool = False) -> Attempt:
    """`generate(messages) -> (text, prompt_tokens, completion_tokens)`."""
    t0 = time.perf_counter()
    msgs = messages(question["question"], schema, dialect, question.get("evidence", ""))
    text, pt, ct = generate(msgs)
    sql = extract_sql(text)
    res = run(sql, db)
    first_sql, first_error = sql, res.error
    gold = gold_rows(question["gold_sql"], db)
    first_ok = same_result(res.rows, gold)
    retried = False
    if retry and res.error:
        retried = True
        text2, pt2, ct2 = generate(retry_messages(msgs, sql, res.error))
        pt, ct = pt + pt2, ct + ct2
        sql = extract_sql(text2)
        res = run(sql, db)
    return Attempt(question["qid"], question["db_id"], sql, res.error, same_result(res.rows, gold), retried,
                   first_ok, time.perf_counter() - t0, pt, ct, first_sql, first_error)


def to_record(a: Attempt) -> dict:
    return asdict(a)
