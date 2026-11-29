# Text-to-SQL with small local models

**Question.** How far can small open models running on a laptop get at turning questions into SQL, what does a fix-the-error retry add, and does a short fine-tune on a Mac close the gap to a model five times larger?

![Accuracy](images/accuracy.png)

## Results (part A)

Qwen2.5-Coder-Instruct, 4-bit, run locally with MLX on an Apple M5 Pro laptop. Execution accuracy with one retry on errors (95% Wilson intervals):

| Question set | 1.5B | 7B |
|---|---|---|
| BIRD mini-dev, SQLite, 2026 revision (500) | 1.0% [0.4, 2.3] | 9.4% [7.1, 12.3] |
| World Bank (30), three example rows per table | 6.7% [1.8, 21.3] | 40% [25, 58] |
| World Bank (30), small lookup tables shown in full | 10% [3.5, 25.6] | **70%** [52, 83] |
| Failed queries fixed by the error retry | 0 of 301 | 2 of 113 |

- **Showing the model the values it needs matters more than retrying.** Listing the six indicator codes lifts the 7B model from 40% to 70% (10 questions gained, 1 lost; McNemar p = 0.01). Without them, 10 of its 18 wrong answers return no rows, mostly because it filters on an indicator name or code that does not match the data.
- **Retrying on an error barely helps.** Most wrong answers run fine and return the wrong rows, which no error message can flag; of the queries that did fail, the 1.5B model fixed none and the 7B model 2.
- **Size matters a lot at this scale.** The 7B model is 4 to 9 times as accurate. On BIRD's 2026 revision (460 of 500 questions rated challenging) both are low; BIRD's own published baselines for it are low even for much larger models.
- **The 1.5B model writes the wrong dialect.** About half its DuckDB answers use MySQL-style backtick quoting, which DuckDB rejects; the 7B model never does.

**Limits.** One greedy run per question and one prompt format (not BIRD's official prompts, so not directly comparable with its leaderboard); 30 World Bank questions give wide intervals.

## Status

Part A done. Part B (LoRA fine-tune of the 1.5B model on the Mac) and part C (execution-reward reinforcement learning, as a Colab notebook) follow.

## Plan

1. **Part A.** Qwen2.5-Coder 1.5B and 7B (4-bit, MLX), with and without one retry that shows the model its SQL error, on BIRD mini-dev (SQLite) and on 30 questions written for a World Bank database.
2. **Part B.** LoRA fine-tune of the 1.5B model with mlx-lm on BIRD training data; compare.
3. **Part C.** Reinforcement learning with an execution reward (GRPO), prepared as a Colab notebook because it needs a GPU.

## The World Bank database

`data/worldbank_indicators.csv` (from the [east-africa-economic-indicators](https://github.com/Sammyjoseph999/east-africa-economic-indicators) project; World Bank data, CC BY 4.0) is stored in long form in DuckDB: `country` (with an `is_aggregate` flag for Sub-Saharan Africa), `indicator`, and one row per `observation`. The 30 questions (`data/wb_questions.jsonl`, 8 easy, 11 medium, 11 hard) need joins, ranking, growth between years, window functions and weighted averages, and several test whether the model leaves out the regional aggregate.

## Data

- [BIRD mini-dev](https://github.com/bird-bench/mini_dev) (Li et al.), CC BY-SA 4.0: questions from the 2026 revision on [Hugging Face](https://huggingface.co/datasets/birdsql/bird_mini_dev) (`data/bird/mini_dev_sqlite.jsonl`), SQLite databases from BIRD's official `minidev.zip` (801 MB, not stored in this repository).
- Models: `mlx-community/Qwen2.5-Coder-1.5B-Instruct-4bit` and `-7B-Instruct-4bit`, Apache 2.0.

## Scoring

A prediction is correct if it returns the same rows as the gold query (order ignored, floats to 4 decimals). Only single read-only SELECT statements are executed, with a timeout.

## Running it

```bash
pip install -r requirements.txt
PYTHONPATH=. python scripts/build_worldbank_db.py
pytest -q
# part A needs the BIRD mini-dev databases in data/bird/ and the two MLX models (see Data)
PYTHONPATH=. python scripts/run_part_a.py PATH/TO/Qwen2.5-Coder-7B-Instruct-4bit qwen-coder-7b
PYTHONPATH=. python scripts/run_part_a.py PATH/TO/Qwen2.5-Coder-7B-Instruct-4bit qwen-coder-7b --only worldbank --full-tables-up-to 20
```

## License

Code: MIT. Data keeps its source licences.
