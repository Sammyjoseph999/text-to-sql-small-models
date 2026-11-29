import json
from pathlib import Path

import pytest

from sqlbench.execute import run, same_result
from sqlbench.harness import answer
from sqlbench.prompt import extract_sql, messages, retry_messages, schema_text
from sqlbench.worldbank import build

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    return build(ROOT / "data" / "worldbank_indicators.csv", tmp_path_factory.mktemp("db") / "wb.duckdb")


def questions():
    return [json.loads(l) for l in (ROOT / "data" / "wb_questions.jsonl").read_text().splitlines()]


def test_every_gold_query_runs_and_returns_rows(db):
    qs = questions()
    assert len(qs) == 30 and len({q["qid"] for q in qs}) == 30
    for q in qs:
        r = run(q["gold_sql"], db)
        assert r.error is None and r.rows, q["qid"]


def test_only_single_selects_run(db):
    assert run("DROP TABLE country", db).error
    assert run("SELECT 1; DELETE FROM country", db).error
    assert run("WITH x AS (SELECT 1 AS a) SELECT a FROM x", db).rows == [(1,)]
    assert "Error" in run("SELECT nope FROM country", db).error


def test_same_result_ignores_order_and_float_noise():
    assert same_result([(1, 2.000001), ("a", 3)], [("a", 3), (1, 2.0)])
    assert not same_result([(1,), (1,)], [(1,)])        # multiset, not set
    assert not same_result(None, [(1,)])


def test_extract_sql():
    assert extract_sql("Here:\n```sql\nSELECT 1;\n```") == "SELECT 1"
    assert extract_sql("```sql\nSELECT 1\n```\nbetter:\n```sql\nSELECT 2\n```") == "SELECT 2"
    assert extract_sql("The answer is SELECT name FROM country;") == "SELECT name FROM country"


def test_schema_and_messages(db):
    s = schema_text(db)
    assert "CREATE TABLE observation" in s and "is_aggregate" in s and "example rows" in s
    m = messages("How many?", s, "DuckDB", hint="use COUNT")
    assert m[0]["role"] == "system" and "Hint: use COUNT" in m[1]["content"]
    assert retry_messages(m, "SELECT x", "no column x")[-1]["content"].startswith("That query failed")


def test_harness_with_a_fake_model_and_retry(db):
    q = questions()[0]
    replies = iter(["```sql\nSELECT valu FROM observation\n```", f"```sql\n{q['gold_sql']}\n```"])
    fake = lambda msgs: (next(replies), 10, 5)
    a = answer(q, db, schema_text(db), "DuckDB", fake, retry=True)
    assert a.retried and not a.correct_before_retry and a.correct and a.prompt_tokens == 20
    b = answer(q, db, schema_text(db), "DuckDB", lambda m: ("```sql\nSELECT valu FROM observation\n```", 1, 1))
    assert not b.correct and b.error and not b.retried
