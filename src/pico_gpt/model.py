from __future__ import annotations

import numpy as np

from pico_gpt.functional import relu, softmax
from pico_gpt.nn import Linear, Module
from pico_gpt.tensor import Parameter, Tensor

# https://njimamath.github.io/Lectures/miscellany/transformer/transformer.html


class Embedding(Module):
    tok_emb: Parameter
    pos_emb: Parameter

    def __init__(
        self,
        vocab_size: int,
        seq_len: int,
        d_model: int,
        rng: np.random.Generator | None = None,
    ) -> None:
        if rng is None:
            rng = np.random.default_rng()
        self.tok_emb = Parameter(rng.normal(0.0, 0.02, size=(vocab_size, d_model)))
        self.pos_emb = Parameter(rng.normal(0.0, 0.02, size=(seq_len, d_model)))

    def forward(self, input_ids: np.ndarray) -> Tensor:
        seq_len = input_ids.shape[-1]
        if not 0 < seq_len <= self.pos_emb.shape[0]:
            raise ValueError("input length must be between 1 and the position embedding length")
        return self.tok_emb[input_ids] + self.pos_emb[:seq_len]


class LayerNorm(Module):
    gamma: Parameter
    beta: Parameter

    def __init__(self, d_model: int, eps: float = 1e-5) -> None:
        self.gamma = Parameter(np.ones(d_model))
        self.beta = Parameter(np.zeros(d_model))
        self.eps = eps

    def forward(self, z: Tensor) -> Tensor:
        mu = z.mean(axis=-1, keepdims=True)
        var = ((z - mu) ** 2).mean(axis=-1, keepdims=True)
        z_hat = (z - mu) / (var + self.eps).sqrt()
        return self.gamma * z_hat + self.beta


def causal_mask(seq_len: int) -> np.ndarray:
    return np.triu(np.full((seq_len, seq_len), -np.inf), k=1)


def padding_mask(input_ids: np.ndarray, pad_id: int) -> np.ndarray:
    return np.where(input_ids == pad_id, -np.inf, 0.0)[..., np.newaxis, :]


class Attention(Module):
    W_q: Linear
    W_k: Linear
    W_v: Linear

    def __init__(
        self,
        d_model: int,
        d_k: int,
        d_v: int,
        rng: np.random.Generator | None = None,
    ) -> None:
        if rng is None:
            rng = np.random.default_rng()
        self.d_k = d_k
        self.W_q = Linear(d_model, d_k, bias=False, rng=rng)
        self.W_k = Linear(d_model, d_k, bias=False, rng=rng)
        self.W_v = Linear(d_model, d_v, bias=False, rng=rng)

    def forward(self, h_tilde: Tensor, mask: np.ndarray) -> Tensor:
        q = self.W_q.forward(h_tilde)
        k = self.W_k.forward(h_tilde)
        v = self.W_v.forward(h_tilde)
        scores = q @ k.mT / float(np.sqrt(self.d_k)) + mask
        attn = softmax(scores, axis=-1)
        return attn @ v


class MultiHeadAttention(Module):
    heads: list[Attention]
    W_o: Linear

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_k: int,
        d_v: int,
        rng: np.random.Generator | None = None,
    ) -> None:
        if rng is None:
            rng = np.random.default_rng()
        self.heads = [Attention(d_model, d_k, d_v, rng) for _ in range(n_heads)]
        self.W_o = Linear(n_heads * d_v, d_model, bias=False, rng=rng)

    def forward(self, h_tilde: Tensor, mask: np.ndarray) -> Tensor:
        outputs = [head.forward(h_tilde, mask) for head in self.heads]
        o = Tensor.concatenate(outputs, axis=-1)
        return self.W_o.forward(o)


class Block(Module):
    ln1: LayerNorm
    attn: MultiHeadAttention
    ln2: LayerNorm
    ffn1: Linear
    ffn2: Linear

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_k: int,
        d_v: int,
        d_ff: int,
        rng: np.random.Generator | None = None,
    ) -> None:
        if rng is None:
            rng = np.random.default_rng()
        self.ln1 = LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads, d_k, d_v, rng)
        self.ln2 = LayerNorm(d_model)
        self.ffn1 = Linear(d_model, d_ff, rng=rng)
        self.ffn2 = Linear(d_ff, d_model, rng=rng)

    def forward(self, h: Tensor, mask: np.ndarray) -> Tensor:
        r = h + self.attn.forward(self.ln1.forward(h), mask)
        f = self.ffn2.forward(relu(self.ffn1.forward(self.ln2.forward(r))))
        return r + f


class Decoder(Module):
    embedding: Embedding
    blocks: list[Block]
    ln_fin: LayerNorm
    to_logits: Linear

    def __init__(
        self,
        vocab_size: int,
        seq_len: int,
        d_model: int,
        n_heads: int,
        d_k: int,
        d_v: int,
        d_ff: int,
        n_layers: int = 2,
        rng: np.random.Generator | None = None,
    ) -> None:
        if rng is None:
            rng = np.random.default_rng()
        self.embedding = Embedding(vocab_size, seq_len, d_model, rng)
        self.blocks = [Block(d_model, n_heads, d_k, d_v, d_ff, rng) for _ in range(n_layers)]
        self.ln_fin = LayerNorm(d_model)
        self.to_logits = Linear(d_model, vocab_size, rng=rng)

    def forward(self, input_ids: np.ndarray) -> Tensor:
        mask = causal_mask(input_ids.shape[-1])
        h = self.embedding.forward(input_ids)
        for block in self.blocks:
            h = block.forward(h, mask)
        g = self.ln_fin.forward(h)
        return self.to_logits.forward(g)


class Encoder(Module):
    embedding: Embedding
    blocks: list[Block]
    ln_fin: LayerNorm

    def __init__(
        self,
        vocab_size: int,
        pad_id: int,
        seq_len: int,
        d_model: int,
        n_heads: int,
        d_k: int,
        d_v: int,
        d_ff: int,
        n_layers: int = 2,
        rng: np.random.Generator | None = None,
    ) -> None:
        if rng is None:
            rng = np.random.default_rng()
        self.pad_id = pad_id
        self.embedding = Embedding(vocab_size, seq_len, d_model, rng)
        self.blocks = [Block(d_model, n_heads, d_k, d_v, d_ff, rng) for _ in range(n_layers)]
        self.ln_fin = LayerNorm(d_model)

    def forward(self, input_ids: np.ndarray) -> Tensor:
        mask = padding_mask(input_ids, self.pad_id)
        h = self.embedding.forward(input_ids)
        for block in self.blocks:
            h = block.forward(h, mask)
        return self.ln_fin.forward(h)
