import json
import sqlite3

from sqlbench.bird import load_questions
from sqlbench.prompt import extract_sql, messages, schema_text
from sqlbench.training import build, hold_out_databases


def make_db(path):
    con = sqlite3.connect(path)
    con.executescript("CREATE TABLE t (a INTEGER); INSERT INTO t VALUES (1), (2);")
    con.close()
    return path


def q(db, sql, i=0):
    return {"qid": f"q{i}", "db_id": db, "question": "How many?", "evidence": "a hint", "gold_sql": sql}


def test_held_out_databases_are_whole_and_deterministic():
    qs = [q(f"db{i % 20}", "SELECT 1", i) for i in range(400)]
    held = hold_out_databases(qs, share=0.1)
    assert held == hold_out_databases(qs, share=0.1) and len(held) == 2


def test_build_drops_bad_examples_and_matches_the_test_prompt(tmp_path):
    db = make_db(tmp_path / "x.sqlite")
    qs = [q(f"db{i}", "SELECT COUNT(*) FROM t", i) for i in range(30)]
    qs += [q("db0", "SELECT nope FROM t"), q("db0", "SELECT a FROM t WHERE a > 9")]
    data, why = build(qs, lambda _: db, schema_text, lambda m: 10, max_tokens=100)
    assert why == {"kept": 30, "query fails": 1, "query returns nothing": 1}
    assert data["train"] and data["valid"]
    m = data["train"][0]["messages"]
    assert m[:2] == messages("How many?", schema_text(db), "SQLite", "a hint")
    assert extract_sql(m[2]["content"]) == "SELECT COUNT(*) FROM t"
    assert build(qs[:30], lambda _: db, schema_text, lambda m: 101, max_tokens=100)[1] == {"too long": 30}


def test_load_questions_reads_both_release_formats(tmp_path):
    rec = {"question_id": 7, "db_id": "x", "question": "?", "evidence": "", "SQL": "SELECT 1", "difficulty": "simple"}
    (tmp_path / "a.json").write_text(json.dumps([rec], indent=1))
    (tmp_path / "b.jsonl").write_text(json.dumps(rec) + "\n")
    assert load_questions(tmp_path / "a.json") == load_questions(tmp_path / "b.jsonl")


def test_long_cells_are_shortened_only_when_asked(tmp_path):
    con = sqlite3.connect(tmp_path / "long.sqlite")
    con.execute("CREATE TABLE t (a TEXT)")
    con.execute("INSERT INTO t VALUES (?)", ["x" * 500])
    con.commit()
    con.close()
    assert "x" * 500 in schema_text(tmp_path / "long.sqlite")
    assert "x" * 101 not in schema_text(tmp_path / "long.sqlite", max_cell=100)
