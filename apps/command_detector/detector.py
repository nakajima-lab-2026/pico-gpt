from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from tokenizer import Tokenizer

from pico_gpt.functional import relu, softmax
from pico_gpt.model import Embedding, Encoder, LayerNorm
from pico_gpt.nn import Linear, Module
from pico_gpt.tensor import Parameter, Tensor


@dataclass(frozen=True)
class Config:
    architecture: str
    seq_len: int
    d_model: int
    d_ff: int
    n_layers: int
    n_heads: int = 1


class FeedForward(Module):
    ln: LayerNorm
    ffn1: Linear
    ffn2: Linear

    def __init__(self, d_model: int, d_ff: int, rng: np.random.Generator) -> None:
        self.ln = LayerNorm(d_model)
        self.ffn1 = Linear(d_model, d_ff, rng=rng)
        self.ffn2 = Linear(d_ff, d_model, rng=rng)

    def forward(self, h: Tensor) -> Tensor:
        return h + self.ffn2.forward(relu(self.ffn1.forward(self.ln.forward(h))))


def masked_mean(h: Tensor, input_ids: np.ndarray) -> Tensor:
    mask = (input_ids != Tokenizer.PAD_ID).astype(np.float32)[..., np.newaxis]
    return (h * mask).sum(axis=-2) / mask.sum(axis=-2)


class TransformerEncoder(Module):
    encoder: Encoder

    def __init__(self, vocab_size: int, config: Config, rng: np.random.Generator) -> None:
        d_head = config.d_model // config.n_heads
        self.encoder = Encoder(
            vocab_size,
            Tokenizer.PAD_ID,
            config.seq_len,
            config.d_model,
            config.n_heads,
            d_head,
            d_head,
            config.d_ff,
            config.n_layers,
            rng,
        )

    def forward(self, input_ids: np.ndarray) -> Tensor:
        h = self.encoder.forward(input_ids)
        return h[..., 0, :]


class NoAttentionEncoder(Module):
    embedding: Embedding
    blocks: list[FeedForward]
    ln_fin: LayerNorm

    def __init__(self, vocab_size: int, config: Config, rng: np.random.Generator) -> None:
        self.embedding = Embedding(vocab_size, config.seq_len, config.d_model, rng)
        self.blocks = [FeedForward(config.d_model, config.d_ff, rng) for _ in range(config.n_layers)]
        self.ln_fin = LayerNorm(config.d_model)

    def forward(self, input_ids: np.ndarray) -> Tensor:
        h = self.embedding.forward(input_ids)
        for block in self.blocks:
            h = block.forward(h)
        return masked_mean(self.ln_fin.forward(h), input_ids)


class BagOfCharsEncoder(Module):
    tok_emb: Parameter
    blocks: list[FeedForward]
    ln_fin: LayerNorm

    def __init__(self, vocab_size: int, config: Config, rng: np.random.Generator) -> None:
        # Transformerと同じ0.02だと、文字の平均をとった時点で分散がLayerNormのeps程度まで縮み、学習が進まない
        self.tok_emb = Parameter(rng.normal(0.0, 1.0, size=(vocab_size, config.d_model)))
        self.blocks = [FeedForward(config.d_model, config.d_ff, rng) for _ in range(config.n_layers)]
        self.ln_fin = LayerNorm(config.d_model)

    def forward(self, input_ids: np.ndarray) -> Tensor:
        h = masked_mean(self.tok_emb[input_ids], input_ids)
        for block in self.blocks:
            h = block.forward(h)
        return self.ln_fin.forward(h)


ENCODERS: dict[str, Callable[[int, Config, np.random.Generator], Module]] = {
    "transformer": TransformerEncoder,
    "no_attention": NoAttentionEncoder,
    "bag": BagOfCharsEncoder,
}


class CommandDetector(Module):
    config: Config
    tokenizer: Tokenizer
    encoder: Module
    to_logits: Linear

    def __init__(self, config: Config, rng: np.random.Generator | None = None) -> None:
        if rng is None:
            rng = np.random.default_rng()
        self.config = config
        self.tokenizer = Tokenizer(config.seq_len)
        self.encoder = ENCODERS[config.architecture](self.tokenizer.vocab_size, config, rng)
        self.to_logits = Linear(config.d_model, 2, rng=rng)

    def forward(self, input_ids: np.ndarray) -> Tensor:
        return self.to_logits.forward(self.encoder.forward(input_ids))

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
