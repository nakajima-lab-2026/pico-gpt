from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from tokenizer import Tokenizer

from pico_gpt.model import Decoder, KVCache
from pico_gpt.nn import Module
from pico_gpt.tensor import Tensor


@dataclass(frozen=True)
class Config:
    words: list[str]
    seq_len: int
    d_model: int
    n_heads: int
    d_k: int
    d_v: int
    d_ff: int
    n_layers: int


class SchoolDecoder(Module):
    config: Config
    tokenizer: Tokenizer
    decoder: Decoder

    def __init__(self, config: Config, rng: np.random.Generator | None = None) -> None:
        if rng is None:
            rng = np.random.default_rng()
        self.config = config
        self.tokenizer = Tokenizer(config.words)
        self.decoder = Decoder(
            self.tokenizer.vocab_size,
            config.seq_len,
            config.d_model,
            config.n_heads,
            config.d_k,
            config.d_v,
            config.d_ff,
            config.n_layers,
            rng,
        )

    def forward(self, input_ids: np.ndarray, cache: list[list[KVCache]] | None = None) -> Tensor:
        return self.decoder.forward(input_ids, cache)

    def save(self, path: Path) -> None:
        # NumPyの型スタブはdictの展開がallow_pickle引数に入りうるとみなすが、パラメータ名と衝突しない
        np.savez(path, config=json.dumps(asdict(self.config)), **self.state_dict())  # pyright: ignore[reportArgumentType]

    @classmethod
    def load(cls, path: Path) -> SchoolDecoder:
        with np.load(path) as arrays:
            state = dict(arrays)
        model = cls(Config(**json.loads(state.pop("config").item())))
        model.load_state_dict(state)
        return model
