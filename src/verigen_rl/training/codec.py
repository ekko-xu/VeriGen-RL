"""Build exact assistant boundaries and share the same action space in rollout and replay."""

import re
from typing import Any

from transformers import AutoTokenizer

from .config import TrainConfig

ROOT = "<verification>"
STOP = "</confidence>"


class TooLong(ValueError):
    """Reject the whole pair rather than damaging a mathematical or XML boundary."""


class Codec:
    """Tiny CPU runs restrict only the grammar. No label or reference enters the sampler."""

    def __init__(self, cfg: TrainConfig) -> None:
        self.limit = cfg.max_seq_len
        self.grammar: list[list[int]] = []
        self.hf: Any = None
        if not cfg.tiny:
            self.hf = AutoTokenizer.from_pretrained(
                cfg.model_path, local_files_only=True, trust_remote_code=False
            )
            self.eos = self.hf.eos_token_id
            self.pad = self.hf.pad_token_id if self.hf.pad_token_id is not None else self.eos
            return
        self.eos, self.pad = 1, 0
        slots = [
            [s] if isinstance(s, str) else s
            for s in (
                "<critique>",
                ["Check ", "Inspect ", "Compare "],
                ["the sign ", "the limit ", "the count "],
                ["before rounding.", "after subtraction.", "at the boundary."],
                "</critique>",
                "<verdict>",
                ["PASS", "FAIL"],
                "</verdict>",
                "<confidence>",
                ["0.1", "0.3", "0.7", "0.9"],
                STOP,
            )
        ]
        pieces = [ROOT, *(s for group in slots for s in group)]
        self.vocab = ["", "", "�", "\n", *map(chr, range(32, 127)), *pieces]
        self.ids = {s: i for i, s in enumerate(self.vocab)}
        self.pattern = re.compile("|".join(map(re.escape, pieces)) + r"|.", re.DOTALL)
        self.grammar = [[self.ids[s] for s in group] for group in slots]
        if cfg.max_new_tokens < len(slots):
            raise ValueError("insufficient space for the tiny XML grammar")

    def encode(self, text: str) -> list[int]:
        if self.hf is not None:
            return self.hf.encode(text, add_special_tokens=False)
        return [self.ids.get(s, 2) for s in self.pattern.findall(text)]

    def decode(self, tokens: list[int]) -> str:
        if self.hf is not None:
            return self.hf.decode(
                tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False
            )
        return "".join(self.vocab[i] if i < len(self.vocab) else "�" for i in tokens)

    def prompt(self, text: str, *, reserve: int = 0, root: bool = True) -> list[int]:
        """Never silently truncate a solution, a target or a verifier instruction."""
        if self.hf is not None:
            text = self.hf.apply_chat_template(
                [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True
            )
        ids = self.encode(text + (ROOT if root else ""))
        if not ids or len(ids) + reserve > self.limit:
            raise TooLong("request exceeds max_seq_len; review the input or generation budget")
        return ids
