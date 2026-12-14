"""Batched greedy generation and scoring with transformers, for machines with an NVIDIA GPU."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import torch

from .execute import run, same_result
from .harness import gold_rows
from .prompt import extract_sql, messages, schema_text


@torch.inference_mode()
def generate(model, tok, chats: list[list[dict]], max_new_tokens: int = 512) -> list[str]:
    texts = [tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True) for c in chats]
    side, tok.padding_side = tok.padding_side, "left"
    batch = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    tok.padding_side = side
    out = model.generate(**batch, max_new_tokens=max_new_tokens, do_sample=False, temperature=None, top_p=None,
                         top_k=None, repetition_penalty=1.0, pad_token_id=tok.pad_token_id)
    return tok.batch_decode(out[:, batch["input_ids"].shape[1]:], skip_special_tokens=True)


def evaluate(model, tok, questions: list[dict], db_of: Callable, out: str | Path, batch_size: int = 8,
             dialect: str = "SQLite", max_cell: int | None = None) -> list[dict]:
    """One query per question, no retry. Each batch is saved as it finishes; a rerun skips saved questions."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["qid"] for l in out.read_text().splitlines()} if out.exists() else set()
    schemas, todo = {}, {}
    for q in questions:                       # a repeated question counts once
        if q["qid"] not in done:
            if q["db_id"] not in schemas:
                schemas[q["db_id"]] = schema_text(db_of(q["db_id"]), max_cell=max_cell)
            todo.setdefault(q["qid"], q)
    todo = sorted(todo.values(), key=lambda q: len(schemas[q["db_id"]]))   # similar lengths share a batch
    was_training = model.training
    model.eval()
    for i in range(0, len(todo), batch_size):
        qs = todo[i:i + batch_size]
        texts = generate(model, tok, [messages(q["question"], schemas[q["db_id"]], dialect, q.get("evidence", "")) for q in qs])
        with out.open("a") as f:
            for q, text in zip(qs, texts):
                sql = extract_sql(text)
                res = run(sql, db_of(q["db_id"]))
                ok = same_result(res.rows, gold_rows(q["gold_sql"], db_of(q["db_id"])))
                f.write(json.dumps({"qid": q["qid"], "db_id": q["db_id"], "sql": sql, "error": res.error, "correct": ok,
                                    "difficulty": q.get("difficulty")}) + "\n")
        print(f"\r{min(i + batch_size, len(todo))}/{len(todo)}", end="", flush=True)
    print()
    model.train(was_training)
    return [json.loads(l) for l in out.read_text().splitlines()]


def generate_in_parts(model, size: int, log: Callable | None = None) -> None:
    """Make `model.generate` handle at most `size` prompts at a time. GRPO asks for every sampled query
    of a step at once, which runs out of memory on long prompts; each query is sampled independently,
    so splitting the batch changes the memory needed and not the method."""
    whole = model.generate

    def generate(input_ids=None, attention_mask=None, **kwargs):
        outs = []
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()   # hand back what the last training pass left cached
        for i in range(0, len(input_ids), size):
            outs.append(whole(input_ids=input_ids[i:i + size], attention_mask=attention_mask[i:i + size], **kwargs))
            if torch.backends.mps.is_available():
                if log:
                    log(torch.mps.current_allocated_memory() / 2**30, torch.mps.driver_allocated_memory() / 2**30)
                torch.mps.empty_cache()
        longest = max(o.shape[1] for o in outs)
        pad = model.generation_config.pad_token_id
        return torch.cat([torch.nn.functional.pad(o, (0, longest - o.shape[1]), value=pad) for o in outs])

    model.generate = generate
