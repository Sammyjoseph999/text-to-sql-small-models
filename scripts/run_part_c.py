"""Part C on an Apple laptop: the same training and tests as part_c_grpo_colab.ipynb, with the same settings.
Run scripts/build_grpo_bundle.py first. BASE_DIR is the 1.5B model in transformers format; for the weights
parts A and B used, run `mlx_lm convert --dequantize` on the 4-bit model. Resumes if interrupted.
Usage: PYTHONPATH=. python scripts/run_part_c.py BASE_DIR [--steps 300] [--longest-first] [--work DIR]"""

import argparse
import json
import zipfile
from pathlib import Path

import torch
from datasets import Dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.trainer_utils import get_last_checkpoint
from trl import GRPOConfig, GRPOTrainer

from sqlbench.bird import database_path, load_questions
from sqlbench.hf_model import evaluate, generate_in_parts
from sqlbench.reward import execution_reward

ROOT = Path(__file__).resolve().parents[1]
MINI = ROOT / "data" / "bird" / "minidev" / "MINIDEV"

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--longest-first", action="store_true", help="memory trial: longest prompts, no tests")
    ap.add_argument("--work", type=Path, default=ROOT / "data" / "grpo")
    args = ap.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    if not (args.work / "grpo_questions.jsonl").exists():
        zipfile.ZipFile(ROOT / "data" / "grpo_bundle.zip").extractall(args.work)
    results = ROOT / "results" / "part_c"
    train_db = lambda d: database_path(args.work / "databases", d)
    test_db = lambda d: database_path(MINI / "dev_databases", d)
    questions = [json.loads(l) for l in (args.work / "grpo_questions.jsonl").read_text().splitlines()]
    train = [q for q in questions if q["split"] == "train"]
    valid = [q for q in questions if q["split"] == "valid"]
    test = load_questions(MINI / "mini_dev_sqlite.json")
    tok = AutoTokenizer.from_pretrained(args.base)
    base = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.bfloat16).to("mps")

    def measure(model, name):
        if args.longest_first:
            return
        v = evaluate(model, tok, valid, train_db, results / f"{name}_valid.jsonl", max_cell=100)
        t = evaluate(model, tok, test, test_db, results / f"{name}_bird2024.jsonl", batch_size=4)
        print(name, "held-out", sum(r["correct"] for r in v), "of", len(v), "| test", sum(r["correct"] for r in t), "of", len(t), flush=True)

    measure(base, "base")
    model = PeftModel.from_pretrained(base, str(args.work / "part_b_adapter"), is_trainable=True)
    measure(model, "part_b")
    torch.mps.empty_cache()

    data = Dataset.from_list([{k: q[k] for k in ("prompt", "db_id", "gold_sql")} for q in train]).shuffle(seed=0)
    if args.longest_first:
        data = data.map(lambda q: {"n": len(q["prompt"][1]["content"])}).sort("n", reverse=True).select(range(8))
    checkpoints = args.work / ("trial" if args.longest_first else "checkpoints")
    config = GRPOConfig(
        output_dir=str(checkpoints), max_steps=args.steps, learning_rate=2e-5, seed=0,
        per_device_train_batch_size=2, num_generations=8, gradient_accumulation_steps=8,   # 2 questions x 8 queries, learned from 2 at a time to save memory
        max_completion_length=256, mask_truncated_completions=True, temperature=1.0, loss_type="grpo", beta=0.0,
        gradient_checkpointing=True, bf16=True, warmup_steps=min(10, args.steps // 10),
        lr_scheduler_type="constant_with_warmup", logging_steps=5 if args.steps > 10 else 1,
        save_steps=10, save_total_limit=2, report_to="none", dataloader_pin_memory=False)
    trainer = GRPOTrainer(model=model, args=config, train_dataset=data, processing_class=tok,
                          reward_funcs=execution_reward(train_db))
    generate_in_parts(model, 8, lambda now, held: print(f"memory GB {now:.1f} in use, {held:.1f} held", flush=True))
    last = get_last_checkpoint(str(checkpoints)) if checkpoints.exists() and not args.longest_first else None
    trainer.train(resume_from_checkpoint=last)
    if not args.longest_first:
        trainer.save_model(str(ROOT / "adapters" / "qwen-coder-1.5b-bird-grpo"))
        (results / "training_log.json").write_text(json.dumps(trainer.state.log_history))
    measure(trainer.accelerator.unwrap_model(trainer.model), "part_c")
