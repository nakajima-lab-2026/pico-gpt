from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from tokenizer import Tokenizer

from pico_gpt.model import EncoderDecoder
from pico_gpt.nn import Module
from pico_gpt.tensor import Tensor

OUTPUT_LEN = len("YYYY-MM-DD")


@dataclass(frozen=True)
class Config:
    architecture: str
    src_seq_len: int
    d_model: int
    n_heads: int
    d_ff: int
    n_layers: int


class DateConverter(Module):
    config: Config
    tokenizer: Tokenizer
    model: EncoderDecoder

    def __init__(self, config: Config, rng: np.random.Generator | None = None) -> None:
        if rng is None:
            rng = np.random.default_rng()
        self.config = config
        self.tokenizer = Tokenizer()
        d_head = config.d_model // config.n_heads
        self.model = EncoderDecoder(
            self.tokenizer.vocab_size,
            Tokenizer.PAD_ID,
            config.src_seq_len,
            OUTPUT_LEN,
            config.d_model,
            config.n_heads,
            d_head,
            d_head,
            config.d_ff,
            config.n_layers,
            rng,
        )

    def encode(self, src_ids: np.ndarray) -> tuple[Tensor, np.ndarray]:
        memory, memory_mask = self.model.encode(src_ids)
        if self.config.architecture == "bottleneck":
            # Attention登場以前のseq2seqのように、入力全体を1本のベクトルに潰してからDecoderに渡す
            keep = (src_ids != Tokenizer.PAD_ID).astype(np.float32)[..., np.newaxis]
            pooled = (memory * keep).sum(axis=-2, keepdims=True) / keep.sum(axis=-2, keepdims=True)
            return pooled, np.zeros((1, 1))
        return memory, memory_mask

    def forward(self, src_ids: np.ndarray, tgt_ids: np.ndarray) -> Tensor:
        return self.model.decode(tgt_ids, *self.encode(src_ids))

    def convert(self, texts: list[str], batch_size: int = 256) -> list[str]:
        """1文字ずつ、最も確率の高い文字を選んで出力を伸ばす（greedy decoding）"""
        src_ids = np.stack([self.tokenizer.encode(t, self.config.src_seq_len) for t in texts])
        outputs: list[str] = []
        for i in range(0, len(src_ids), batch_size):
            memory, memory_mask = self.encode(src_ids[i : i + batch_size])
            tgt_ids = np.full((len(src_ids[i : i + batch_size]), 1), Tokenizer.BOS_ID)
            for _ in range(OUTPUT_LEN):
                logits = self.model.decode(tgt_ids, memory, memory_mask)
                next_ids = logits.data[:, -1].argmax(axis=-1)
                tgt_ids = np.concatenate([tgt_ids, next_ids[:, np.newaxis]], axis=1)
            outputs += [self.tokenizer.decode(ids) for ids in tgt_ids[:, 1:]]
        return outputs

    def save(self, path: Path) -> None:
        # NumPyの型スタブはdictの展開がallow_pickle引数に入りうるとみなすが、パラメータ名と衝突しない
        np.savez(path, config=json.dumps(asdict(self.config)), **self.state_dict())  # pyright: ignore[reportArgumentType]

    @classmethod
    def load(cls, path: Path) -> DateConverter:
        with np.load(path) as arrays:
            state = dict(arrays)
        model = cls(Config(**json.loads(state.pop("config").item())))
        model.load_state_dict(state)
        return model
