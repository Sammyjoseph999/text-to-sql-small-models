"""Greedy generation from a local MLX model, in-process (no server)."""

from __future__ import annotations


class MLXChat:
    """Callable: messages -> (text, prompt_tokens, completion_tokens). Greedy decoding."""

    def __init__(self, path: str, max_tokens: int = 512, adapter: str | None = None):
        from mlx_lm import load

        self.model, self.tokenizer = load(path, adapter_path=adapter)
        self.max_tokens = max_tokens

    def __call__(self, messages: list[dict]) -> tuple[str, int, int]:
        from mlx_lm import generate

        prompt = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        text = generate(self.model, self.tokenizer, prompt=prompt, max_tokens=self.max_tokens, verbose=False)
        return text, len(self.tokenizer.encode(prompt)), len(self.tokenizer.encode(text))
