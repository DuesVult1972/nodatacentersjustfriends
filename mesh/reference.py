"""Independent `transformers` oracle used to verify the distributed runtime."""
from __future__ import annotations

import torch


class Reference:
    def __init__(self, model_dir: str, dtype=torch.float32):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_dir, dtype=dtype, low_cpu_mem_usage=True
        ).eval()
        self.dtype = dtype

    def chat_ids(self, prompt: str, system: str | None = None, thinking: bool = False):
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=thinking)
        return self.tokenizer.encode(text, add_special_tokens=False)

    @torch.no_grad()
    def prefill(self, ids: list[int]):
        """Returns (logits [n, vocab], last hidden state [n, hidden])."""
        out = self.model(
            input_ids=torch.tensor([ids]),
            output_hidden_states=True,
            use_cache=True,
        )
        return out.logits[0].float().numpy(), out.hidden_states[-1][0].float().numpy()

    @torch.no_grad()
    def greedy(self, ids: list[int], steps: int = 8):
        """Greedy decode from the prompt; returns tokens, per-step top logits."""
        out = self.model(input_ids=torch.tensor([ids]), use_cache=True)
        past = out.past_key_values
        produced, tokens = [], list(ids)
        logits = out.logits[0, -1].float()
        for _ in range(steps):
            token = int(torch.argmax(logits).item())
            produced.append(token)
            tokens.append(token)
            if token in set(self.tokenizer.all_special_ids):
                break
            out = self.model(input_ids=torch.tensor([[token]]), past_key_values=past,
                            use_cache=True)
            past = out.past_key_values
            logits = out.logits[0, -1].float()
        return produced
