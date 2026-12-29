# Text-to-SQL with small local models

**Question.** How far can small open models running on a laptop get at turning questions into SQL, what does a fix-the-error retry add, and how much of the gap to a model five times larger can training on a laptop close?

![Accuracy](images/accuracy.png)

## Results

Qwen2.5-Coder-Instruct, 4-bit, run locally with MLX on an Apple M5 Pro laptop. "Tuned" is the 1.5B model after a LoRA fine-tune on the same laptop. Execution accuracy with one retry on errors (95% Wilson intervals):

| Question set | 1.5B | 1.5B tuned | 7B |
|---|---|---|---|
| BIRD mini-dev 2024 (500) | 22.2% [18.8, 26.0] | **28.2%** [24.4, 32.3] | 48.8% [44.4, 53.2] |
| BIRD mini-dev 2026, much harder (500) | 1.0% [0.4, 2.3] | 1.2% [0.6, 2.6] | 9.4% [7.1, 12.3] |
| World Bank (30), three example rows per table | 6.7% [1.8, 21.3] | 10% [3.5, 25.6] | 40% [25, 58] |
| World Bank (30), small lookup tables shown in full | 10% [3.5, 25.6] | 13% [5.3, 29.7] | **70%** [52, 83] |

By BIRD's own, slightly looser rule, the 2024 scores are 24.0%, 31.4% and 52.4%.

- **The fine-tune helps, but doesn't close the gap.** On BIRD 2024 the tuned model gains 71 questions and loses 41 (McNemar p = 0.006). It still trails the untouched 7B model by 21 points.
- **The gain doesn't carry over.** There is no measurable change on BIRD's harder 2026 questions or on the World Bank database. The training data is all SQLite, and the tuned model still writes backtick quoting that DuckDB rejects.
- **It learned to write queries that run more than queries that are right.** On BIRD 2024, made-up column names fall from 194 to 115, while answers that run but return the wrong rows rise from 170 to 218.
- **Showing the model the values it needs matters a lot for the 7B model.** Listing the six indicator codes lifts it from 40% to 70% (10 questions gained, 1 lost; p = 0.01).
- **One retry with the error message helps a little, where the questions are within reach.** On BIRD 2024 it adds 1 to 2 points. The small model mostly ignores the error: it repeats the same query 174 times out of 257. On the other sets the retry fixes almost nothing.

- **Rewarding right answers may add a little more.** A further round of training on query results takes BIRD 2024 from 27.1% to 30.7% without a retry, but the evidence is borderline (see [Part C](#part-c-training-on-results)).

**Limits.** One run of each training stage, with one seed and one set of settings. BIRD reports Qwen2.5-3B going from 26% to 46% on mini-dev after training on the same data with a different prompt and recipe, so more is possible. One greedy run per question and one prompt format, not BIRD's official one, so scores are not directly comparable with its leaderboard. BIRD's questions are public and may have been in the models' pretraining data. 30 World Bank questions give wide intervals.

## The fine-tune

LoRA (rank 16, last 16 layers) with `mlx-lm`, on 5,108 examples from BIRD's filtered training set, with whole databases held out for validation (599 examples). No training database appears in the test sets. Two passes took just under three hours; validation loss stopped improving within the first. The version tested is the saved checkpoint with the lowest validation loss (step 1,500), a rule fixed before any test question was run. Settings are in `lora_config.yaml`.

## Part C: training on results

Part B copies reference queries. Part C continues from its adapter with GRPO: the model writes 8 queries per question, each is executed, and those returning the right rows are reinforced (reward 1 for the right rows, 0.1 for a query that only runs, 0 for an error). It ran for 300 steps on the laptop, drawing from 2,338 BIRD training questions on databases under 20 MB. The settings, and the choice to test the final adapter, were fixed before testing.

All three stages tested with the same code, one query per question, no retry:

| Question set | 1.5B | Part B (tuned) | Part C (rewarded) | C vs B: gained, lost |
|---|---|---|---|---|
| BIRD mini-dev 2024 (498) | 19.5% [16.2, 23.2] | 27.1% [23.4, 31.2] | **30.7%** [26.8, 34.9] | 46, 28 (p = 0.047) |
| The same, by BIRD's rule | 21.3% | 30.5% | 33.3% | 44, 30 (p = 0.13) |
| Held-out training databases (263) | 27.8% [22.7, 33.5] | 49.4% [43.4, 55.4] | 52.1% [46.1, 58.1] | 31, 24 (p = 0.42) |

For comparison, the 7B model gets 47.2% on the 498 questions without a retry.

![Part C](images/part_c.png)

- **Part C scores higher on every check, but the gain over part B could still be chance.** Only one of the three comparisons falls below 0.05, and only just.
- **More queries run, but a running query is no more likely to be right.** Failed queries fall from 155 to 109, while the share of running queries that are right stays at 39%, about what it was before any training (40%). Of the 46 questions gained, 22 had failed to run under part B and 24 had returned the wrong rows.
- Training ran out of memory at step 35 and resumed from step 25, sampling 8 queries at a time instead of 16. That changes the memory needed, not the method.

It runs on an Apple laptop with 24 GB of memory (`scripts/run_part_c.py`). [`part_c_grpo_colab.ipynb`](part_c_grpo_colab.ipynb) has the same settings for Colab, but has not been run on an NVIDIA GPU; its first cell explains the setup.

## The three parts

1. **Part A.** Qwen2.5-Coder 1.5B and 7B (4-bit, MLX), with and without one retry that shows the model its SQL error, on BIRD mini-dev (SQLite, 2024 and 2026 releases) and on 30 questions written for a World Bank database.
2. **Part B.** LoRA fine-tune of the 1.5B model with mlx-lm on BIRD training data; compare.
3. **Part C.** Reinforcement learning with an execution reward (GRPO), continuing from part B, on the same laptop.

## The World Bank database

`data/worldbank_indicators.csv` (from the [east-africa-economic-indicators](https://github.com/Sammyjoseph999/east-africa-economic-indicators) project; World Bank data, CC BY 4.0) is stored in long form in DuckDB: `country` (with an `is_aggregate` flag for Sub-Saharan Africa), `indicator`, and one row per `observation`. The 30 questions and their reference queries (`data/wb_questions.jsonl`, 8 easy, 11 medium, 11 hard) were written with a language model's help. Tests check that every reference query runs and returns rows, which does not prove that each one is right. The questions need joins, ranking, growth between years, window functions and weighted averages, and several test whether the model leaves out the regional aggregate.

## Data

- [BIRD mini-dev](https://github.com/bird-bench/mini_dev) (Li et al.), CC BY-SA 4.0: 2026 questions from [Hugging Face](https://huggingface.co/datasets/birdsql/bird_mini_dev); 2024 questions and the SQLite databases from BIRD's official `minidev.zip` (801 MB).
- [BIRD filtered training set](https://huggingface.co/datasets/birdsql/bird23-train-filtered), CC BY-SA 4.0: 6,601 questions, with databases from BIRD's official `train.zip` (8.9 GB). None of the BIRD data is stored in this repository; `scripts/fetch_bird.sh` downloads it.
- Models: `mlx-community/Qwen2.5-Coder-1.5B-Instruct-4bit` and `-7B-Instruct-4bit`, Apache 2.0.

## Scoring

A prediction is correct if it returns the same rows as the gold query (order ignored, floats to 4 decimals). `results/bird_rule.csv` holds the BIRD scores by BIRD's own rule as well, which compares sets of rows and so ignores duplicates. Only single read-only SELECT statements are executed, with a timeout.

## Running it

```bash
pip install -r requirements.txt
PYTHONPATH=. python scripts/build_worldbank_db.py
pytest -q

# part A: needs the two MLX models (see Data)
scripts/fetch_bird.sh
PYTHONPATH=. python scripts/run_part_a.py PATH/TO/Qwen2.5-Coder-7B-Instruct-4bit qwen-coder-7b
PYTHONPATH=. python scripts/run_part_a.py PATH/TO/Qwen2.5-Coder-7B-Instruct-4bit qwen-coder-7b --only bird2024
PYTHONPATH=. python scripts/run_part_a.py PATH/TO/Qwen2.5-Coder-7B-Instruct-4bit qwen-coder-7b --only worldbank --full-tables-up-to 20

# part B: about 40 GB of disk for the training databases, and three hours of training
scripts/fetch_bird.sh train
PYTHONPATH=. python scripts/prepare_lora_data.py PATH/TO/Qwen2.5-Coder-1.5B-Instruct-4bit data/bird/train/train_databases
scripts/train_lora.sh PATH/TO/Qwen2.5-Coder-1.5B-Instruct-4bit
# copy the checkpoint with the lowest validation loss to BEST/adapters.safetensors, beside adapter_config.json
scripts/run_part_b.sh PATH/TO/Qwen2.5-Coder-1.5B-Instruct-4bit BEST

# part C: expects the chosen checkpoint in adapters/qwen-coder-1.5b-bird-best; needs torch, transformers, peft, datasets and trl
PYTHONPATH=. python scripts/build_grpo_bundle.py PATH/TO/Qwen2.5-Coder-1.5B-Instruct-4bit
mlx_lm convert --dequantize --dtype float16 --hf-path PATH/TO/Qwen2.5-Coder-1.5B-Instruct-4bit --mlx-path BASE_DIR
PYTORCH_MPS_HIGH_WATERMARK_RATIO=1.0 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.8 PYTHONPATH=. python scripts/run_part_c.py BASE_DIR
PYTHONPATH=. python scripts/rescore_bird.py
```

## License

Code: MIT. Data keeps its source licences.
