# Text-to-SQL with small local models

**Question.** How far can small open models running on a laptop get at turning questions into SQL, what does a fix-the-error retry add, and does a short fine-tune on a Mac close the gap to a model five times larger?

**Status.** Work in progress. The database, question set and execution-accuracy harness are in place and tested; model runs follow.

## Plan

1. **Part A.** Qwen2.5-Coder 1.5B and 7B (4-bit, MLX), with and without one retry that shows the model its SQL error, on BIRD mini-dev (SQLite) and on 30 questions written for a World Bank database.
2. **Part B.** LoRA fine-tune of the 1.5B model with mlx-lm on BIRD training data; compare.
3. **Part C.** Reinforcement learning with an execution reward (GRPO), prepared as a Colab notebook because it needs a GPU.

## The World Bank database

`data/worldbank_indicators.csv` (from the [east-africa-economic-indicators](https://github.com/Sammyjoseph999/east-africa-economic-indicators) project; World Bank data, CC BY 4.0) is stored in long form in DuckDB: `country` (with an `is_aggregate` flag for Sub-Saharan Africa), `indicator`, and one row per `observation`. The 30 questions (`data/wb_questions.jsonl`, 8 easy, 11 medium, 11 hard) need joins, ranking, growth between years, window functions and weighted averages, and several test whether the model leaves out the regional aggregate.

## Scoring

A prediction is correct if it returns the same rows as the gold query (order ignored, floats to 4 decimals). Only single read-only SELECT statements are executed, with a timeout.

## Running it

```bash
pip install -r requirements.txt
PYTHONPATH=. python scripts/build_worldbank_db.py
pytest -q
```

## License

Code: MIT. Data keeps its source licences.
