from __future__ import annotations

import string

import numpy as np


class Tokenizer:
    PAD_ID = 0
    CLS_ID = 1
    CHARS = string.digits + string.ascii_lowercase + string.punctuation + " "

    seq_len: int
    stoi: dict[str, int]

    def __init__(self, seq_len: int) -> None:
        self.seq_len = seq_len
        self.stoi = {c: i for i, c in enumerate(self.CHARS, start=self.CLS_ID + 1)}

    @property
    def vocab_size(self) -> int:
        return len(self.stoi) + 2

    def encode(self, text: str) -> np.ndarray:
        """小文字化して1文字1トークンにし、先頭に[CLS]を置いてseq_lenまで切り捨てまたは[PAD]で埋める"""
        ids = [self.CLS_ID] + [self.stoi[c] for c in text.lower()[: self.seq_len - 1]]
        return np.array(ids + [self.PAD_ID] * (self.seq_len - len(ids)))
