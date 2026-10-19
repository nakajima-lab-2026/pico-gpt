from __future__ import annotations

import string

import numpy as np


class Tokenizer:
    """入力と出力で共通の、小文字化した1文字1トークンの語彙"""

    PAD_ID = 0
    BOS_ID = 1
    CHARS = string.digits + string.ascii_lowercase + " ,/-"

    stoi: dict[str, int]
    itos: dict[int, str]

    def __init__(self) -> None:
        self.stoi = {c: i for i, c in enumerate(self.CHARS, start=self.BOS_ID + 1)}
        self.itos = {i: c for c, i in self.stoi.items()}

    @property
    def vocab_size(self) -> int:
        return len(self.stoi) + 2

    def encode(self, text: str, length: int) -> np.ndarray:
        ids = [self.stoi[c] for c in text.lower()]
        if len(ids) > length:
            raise ValueError(f"{text!r} is longer than {length} characters")
        return np.array(ids + [self.PAD_ID] * (length - len(ids)))

    def decode(self, ids: np.ndarray) -> str:
        return "".join(self.itos.get(int(i), "") for i in ids)
