from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np


class Tokenizer:
    """1 単語 = 1 トークン。句読点は捨てる（ノートの「各文はちょうど N 個の単語」に合わせる）"""

    words: list[str]  # 番号 → 単語。ノートの語彙 V = {1, ..., K} を 0 始まりにしたもの
    stoi: dict[str, int]  # 単語 → 番号

    def __init__(self, words: list[str]) -> None:
        self.words = words
        self.stoi = {w: i for i, w in enumerate(words)}

    @classmethod
    def from_vocab_file(cls, path: Path) -> Tokenizer:
        vocab = json.loads(path.read_text(encoding="utf-8"))
        return cls(vocab["vocab"])  # 句読点と特殊トークンを含まない単語だけの一覧

    @property
    def vocab_size(self) -> int:
        return len(self.words)  # ノートの K

    def encode(self, text: str) -> np.ndarray:
        return np.array([self.stoi[w] for w in re.findall(r"[a-z]+", text)])

    def decode(self, ids: np.ndarray) -> str:
        # 確認用: 番号列を単語の文に戻して、encode の結果を目で確かめるために書いた。学習では使わない
        return " ".join(self.words[i] for i in ids)


def load_sentences(path: Path, tokenizer: Tokenizer) -> np.ndarray:
    """jsonl の各行の text を番号列にして縦に積む。形 (M, N)"""
    lines = path.read_text(encoding="utf-8").splitlines()
    return np.stack([tokenizer.encode(json.loads(line)["text"]) for line in lines if line])
