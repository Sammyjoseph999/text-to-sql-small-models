"""Schema description, prompt and SQL extraction."""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path

import duckdb

SYSTEM = ("You write one SQL query that answers the question. Use only the tables and columns in "
          "the schema. Return only the query in a ```sql code block.")


def schema_text(db: str | Path, sample_rows: int = 3, full_tables_up_to: int = 0,
                max_cell: int | None = None) -> str:
    """CREATE statements plus a few example rows per table, read from the database itself.
    Tables with at most `full_tables_up_to` rows are listed in full (lookup tables such as
    a list of indicator codes). `max_cell` shortens longer text values in the example rows."""
    def short(rows):
        if max_cell is None:
            return rows
        return [tuple(str(v)[:max_cell] + "..." if isinstance(v, (str, bytes)) and len(v) > max_cell else v
                      for v in r) for r in rows]

    db = str(db)
    parts = []
    if db.endswith(".duckdb"):
        con = duckdb.connect(db, read_only=True)
        tables = [r[0] for r in con.execute("SELECT table_name FROM information_schema.tables ORDER BY 1").fetchall()]
        for t in tables:
            ddl = con.execute("SELECT sql FROM duckdb_tables() WHERE table_name = ?", [t]).fetchone()[0]
            n = con.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0]
            if n <= full_tables_up_to:
                all_rows = con.execute(f'SELECT * FROM "{t}"').fetchall()
                parts.append(f"{ddl}\n-- all {n} rows: {all_rows}")
            else:
                rows = con.execute(f'SELECT * FROM "{t}" LIMIT {sample_rows}').fetchall()
                parts.append(f"{ddl}\n-- example rows: {short(rows)}")
        con.close()
    else:
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        for name, ddl in con.execute("SELECT name, sql FROM sqlite_master WHERE type = 'table' ORDER BY name"):
            rows = con.execute(f'SELECT * FROM "{name}" LIMIT {sample_rows}').fetchall()
            parts.append(f"{ddl}\n-- example rows: {short(rows)}")
        con.close()
    return "\n\n".join(parts)


def messages(question: str, schema: str, dialect: str, hint: str = "") -> list[dict]:
    user = f"Database ({dialect}):\n{schema}\n\n"
    if hint:
        user += f"Hint: {hint}\n\n"
    user += f"Question: {question}"
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def retry_messages(previous: list[dict], sql: str, error: str) -> list[dict]:
    """One follow-up turn with the database's error message."""
    return previous + [{"role": "assistant", "content": f"```sql\n{sql}\n```"},
                       {"role": "user", "content": f"That query failed with: {error}\nFix it. Return only the corrected query in a ```sql code block."}]


def extract_sql(text: str) -> str:
    """The last ```sql block, else the last ``` block, else the text from the first SELECT/WITH."""
    blocks = re.findall(r"```(?:sql)?\s*(.*?)```", text, flags=re.S | re.I)
    if blocks:
        return blocks[-1].strip().rstrip(";").strip()
    m = re.search(r"(?is)\b(select|with)\b.*", text)
    return m.group(0).strip().rstrip(";").strip() if m else text.strip()
