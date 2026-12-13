"""The execution reward for part C: run the model's query and compare its rows with the gold rows."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from .execute import run, same_result
from .harness import gold_rows
from .prompt import extract_sql


def score(text: str, db: str | Path, gold: list[tuple], runs: float = 0.1, timeout: float = 10.0) -> float:
    """1 for the right rows, `runs` for a query that only runs, 0 for one that fails."""
    res = run(extract_sql(text), db, timeout=timeout)
    if res.error:
        return 0.0
    return 1.0 if same_result(res.rows, gold) else runs


def execution_reward(db_of: Callable[[str], Path], runs: float = 0.1, timeout: float = 10.0) -> Callable:
    """A reward function for TRL's GRPOTrainer. The dataset needs `db_id` and `gold_sql` columns."""
    gold: dict[tuple[str, str], list[tuple]] = {}

    def reward(completions, db_id, gold_sql, **kwargs) -> list[float]:
        out = []
        for completion, d, g in zip(completions, db_id, gold_sql):
            if (d, g) not in gold:
                gold[(d, g)] = gold_rows(g, db_of(d))
            text = completion if isinstance(completion, str) else completion[0]["content"]
            out.append(score(text, db_of(d), gold[(d, g)], runs, timeout))
        return out

    reward.__name__ = "execution_reward"
    return reward
