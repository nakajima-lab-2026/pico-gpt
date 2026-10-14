from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np


class Tokenizer:
    words: list[str]
    stoi: dict[str, int]

    def __init__(self, words: list[str]) -> None:
        self.words = words
        self.stoi = {w: i for i, w in enumerate(words)}

    @classmethod
    def from_vocab_file(cls, path: Path) -> Tokenizer:
        vocab = json.loads(path.read_text(encoding="utf-8"))
        return cls(vocab["vocab"])

    @property
    def vocab_size(self) -> int:
        return len(self.words)

    def encode(self, text: str) -> np.ndarray:
        return np.array([self.stoi[w] for w in re.findall(r"[a-z]+", text)])

    def decode(self, ids: np.ndarray) -> str:
        return " ".join(self.words[i] for i in ids)


def load_sentences(path: Path, tokenizer: Tokenizer) -> np.ndarray:
    lines = path.read_text(encoding="utf-8").splitlines()
    return np.stack([tokenizer.encode(json.loads(line)["text"]) for line in lines if line])
