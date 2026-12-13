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
    assert "valu " in a.first_sql and a.first_error and a.error is None
    b = answer(q, db, schema_text(db), "DuckDB", lambda m: ("```sql\nSELECT valu FROM observation\n```", 1, 1))
    assert not b.correct and b.error and not b.retried


def test_summary_helpers(tmp_path):
    from sqlbench.summary import accuracy_table, error_type, load_runs, wilson
    lo, hi = wilson(10, 100)
    assert lo == pytest.approx(0.0552, abs=1e-3) and hi == pytest.approx(0.1744, abs=1e-3)
    assert error_type(None, True) == "correct" and error_type(None, False) == "ran, wrong result"
    assert error_type("OperationalError: no such column: x", False) == "unknown column"
    assert error_type("ParserException: Parser Error: syntax error", False) == "syntax error"
    (tmp_path / "m-1_wb.jsonl").write_text('{"qid": "a", "correct": true, "correct_before_retry": false}\n'
                                           '{"qid": "b", "correct": false, "correct_before_retry": false}\n')
    t = accuracy_table(load_runs(tmp_path)).set_index("condition")
    assert t.loc["with retry", "correct"] == 1 and t.loc["no retry", "correct"] == 0


def test_schema_can_list_small_tables_in_full(db):
    short, full = schema_text(db), schema_text(db, full_tables_up_to=20)
    assert "FP.CPI.TOTL.ZG" not in short.split("CREATE TABLE observation")[0] or "all 6 rows" not in short
    assert "all 6 rows" in full and "FP.CPI.TOTL.ZG" in full and "all 7 rows" in full


def test_same_set_is_birds_rule():
    from sqlbench.execute import same_set
    assert same_set([(1,), (1,)], [(1,)]) and not same_result([(1,), (1,)], [(1,)])
    assert not same_set([(1.00001,)], [(1.0,)]) and not same_set(None, [])


def test_paired_counts_repeated_questions_once():
    import pandas as pd
    from sqlbench.summary import paired
    rows = [("new", "a", True), ("new", "a", True), ("new", "b", False), ("new", "c", True),
            ("old", "a", False), ("old", "a", False), ("old", "b", True), ("old", "c", True)]
    df = pd.DataFrame(rows, columns=["model", "qid", "correct"]).assign(set="s")
    r = paired(df, "s", "new", "old")
    assert (r["questions"], r["gained"], r["lost"], r["p"]) == (3, 1, 1, 1.0)
