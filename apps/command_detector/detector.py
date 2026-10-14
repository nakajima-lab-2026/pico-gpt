from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from tokenizer import Tokenizer

from pico_gpt.functional import softmax
from pico_gpt.model import Encoder
from pico_gpt.nn import Linear, Module
from pico_gpt.tensor import Tensor


@dataclass(frozen=True)
class Config:
    seq_len: int
    d_model: int
    n_heads: int
    d_k: int
    d_v: int
    d_ff: int
    n_layers: int


class CommandDetector(Module):
    config: Config
    tokenizer: Tokenizer
    encoder: Encoder
    to_logits: Linear

    def __init__(self, config: Config, rng: np.random.Generator | None = None) -> None:
        if rng is None:
            rng = np.random.default_rng()
        self.config = config
        self.tokenizer = Tokenizer(config.seq_len)
        self.encoder = Encoder(
            self.tokenizer.vocab_size,
            Tokenizer.PAD_ID,
            config.seq_len,
            config.d_model,
            config.n_heads,
            config.d_k,
            config.d_v,
            config.d_ff,
            config.n_layers,
            rng,
        )
        self.to_logits = Linear(config.d_model, 2, rng=rng)

    def forward(self, input_ids: np.ndarray) -> Tensor:
        h = self.encoder.forward(input_ids)
        h_cls = h[..., 0, :]
        return self.to_logits.forward(h_cls)

    def save(self, path: Path) -> None:
        # NumPyの型スタブはdictの展開がallow_pickle引数に入りうるとみなすが、パラメータ名と衝突しない
        np.savez(path, config=json.dumps(asdict(self.config)), **self.state_dict())  # pyright: ignore[reportArgumentType]

    @classmethod
    def load(cls, path: Path) -> CommandDetector:
        with np.load(path) as arrays:
            state = dict(arrays)
        model = cls(Config(**json.loads(state.pop("config").item())))
        model.load_state_dict(state)
        return model


def command_probability(model: CommandDetector, input_ids: np.ndarray, batch_size: int = 64) -> np.ndarray:
    batches = [input_ids[i : i + batch_size] for i in range(0, len(input_ids), batch_size)]
    return np.concatenate([softmax(model.forward(b)).data[:, 1] for b in batches])
