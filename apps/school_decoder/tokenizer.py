from __future__ import annotations

import re

import numpy as np


class Tokenizer:
    words: list[str]
    stoi: dict[str, int]

    def __init__(self, words: list[str]) -> None:
        self.words = words
        self.stoi = {w: i for i, w in enumerate(words)}

    @property
    def vocab_size(self) -> int:
        return len(self.words)

    def encode(self, text: str) -> np.ndarray:
        words = re.findall(r"[a-z]+", text.lower())
        unknown = [w for w in words if w not in self.stoi]
        if unknown:
            raise ValueError(f"not in vocab: {unknown}")
        return np.array([self.stoi[w] for w in words])

    def decode(self, ids: np.ndarray) -> str:
        return " ".join(self.words[i] for i in ids)
