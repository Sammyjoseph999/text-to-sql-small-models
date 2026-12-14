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


def test_mlx_adapter_converts_to_the_same_update(tmp_path):
    import json
    import numpy as np
    from safetensors.numpy import load_file, save_file
    from sqlbench.convert import mlx_to_peft
    rng = np.random.default_rng(0)
    a, b, x = (rng.normal(size=s).astype("float32") for s in ((6, 2), (2, 5), (3, 6)))
    path = "model.layers.12.self_attn.q_proj"
    save_file({f"{path}.lora_a": a, f"{path}.lora_b": b}, tmp_path / "adapters.safetensors")
    (tmp_path / "adapter_config.json").write_text(json.dumps({"lora_parameters": {"rank": 2, "scale": 2.0}}))
    cfg = mlx_to_peft(tmp_path, tmp_path / "peft", "base")
    t = load_file(tmp_path / "peft" / "adapter_model.safetensors")
    A, B = (t[f"base_model.model.{path}.lora_{k}.weight"] for k in "AB")
    assert A.shape == (2, 6) and B.shape == (5, 2) and cfg["layers_to_transform"] == [12]
    assert np.allclose(cfg["lora_alpha"] / cfg["r"] * x @ A.T @ B.T, 2.0 * x @ a @ b, atol=1e-5)


def test_execution_reward(tmp_path):
    import sqlite3
    from sqlbench.reward import execution_reward
    db = tmp_path / "d.sqlite"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE t (x INTEGER)")
    con.executemany("INSERT INTO t VALUES (?)", [(1,), (2,)])
    con.commit(); con.close()
    reward = execution_reward(lambda d: tmp_path / f"{d}.sqlite")
    say = lambda sql: [{"role": "assistant", "content": f"```sql\n{sql}\n```"}]
    sqls = ["SELECT x FROM t ORDER BY x DESC", "SELECT x FROM t LIMIT 1", "SELECT y FROM t", "DROP TABLE t"]
    got = reward(completions=[say(s) for s in sqls], db_id=["d"] * 4, gold_sql=["SELECT x FROM t"] * 4)
    assert got == [1.0, 0.1, 0.0, 0.0]


def test_generating_in_parts_returns_every_prompt_in_order():
    import pytest
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace
    from sqlbench.hf_model import generate_in_parts
    sizes = []

    def generate(input_ids, attention_mask, extra):
        sizes.append(len(input_ids))
        return torch.cat([input_ids, input_ids[:, :1].repeat(1, extra + len(sizes))], dim=1)   # each part longer

    model = SimpleNamespace(generate=generate, generation_config=SimpleNamespace(pad_token_id=-1))
    generate_in_parts(model, 2)
    ids = torch.arange(5).unsqueeze(1).repeat(1, 3)
    out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), extra=1)
    assert sizes == [2, 2, 1] and out.shape == (5, 7)
    assert out[:, 0].tolist() == [0, 1, 2, 3, 4] and out[0].tolist() == [0] * 5 + [-1] * 2
