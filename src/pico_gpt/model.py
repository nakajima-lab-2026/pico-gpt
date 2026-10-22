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

    def forward(self, input_ids: np.ndarray, start_pos: int = 0) -> Tensor:
        end_pos = start_pos + input_ids.shape[-1]
        if not start_pos < end_pos <= self.pos_emb.shape[0]:
            raise ValueError("input must be non-empty and fit within the position embedding length")
        return self.tok_emb[input_ids] + self.pos_emb[start_pos:end_pos]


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


def causal_mask(seq_len: int, past_len: int = 0) -> np.ndarray:
    """形は`(seq_len, past_len + seq_len)`。`past_len`個のキャッシュ済みの位置に続くi番目のクエリは、位置`past_len + i`までのキーだけを見る"""
    return np.triu(np.full((seq_len, past_len + seq_len), -np.inf), k=past_len + 1)


def padding_mask(input_ids: np.ndarray, pad_id: int) -> np.ndarray:
    return np.where(input_ids == pad_id, -np.inf, 0.0)[..., np.newaxis, :]


class KVCache:
    """1ヘッドの自己注意がこれまでの位置について計算したキーと値。HF transformersの`DynamicCache`の1層をさらに1ヘッド分に切り出したもの"""

    k: np.ndarray | None
    v: np.ndarray | None

    def __init__(self) -> None:
        self.k = None
        self.v = None

    def __len__(self) -> int:
        return 0 if self.k is None else self.k.shape[-2]

    def update(self, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
        """新しい位置のキーと値を末尾に積み、キャッシュ済みの位置も含めたキーと値を返す"""
        if self.k is not None and self.v is not None:
            k = Tensor.concatenate([Tensor(self.k), k], axis=-2)
            v = Tensor.concatenate([Tensor(self.v), v], axis=-2)
        self.k, self.v = k.data, v.data
        return k, v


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

    def forward(self, h_q: Tensor, h_kv: Tensor, mask: np.ndarray, cache: KVCache | None = None) -> Tensor:
        q = self.W_q.forward(h_q)
        k = self.W_k.forward(h_kv)
        v = self.W_v.forward(h_kv)
        if cache is not None:
            k, v = cache.update(k, v)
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

    def forward(self, h_q: Tensor, h_kv: Tensor, mask: np.ndarray, cache: list[KVCache] | None = None) -> Tensor:
        caches = cache if cache is not None else [None] * len(self.heads)
        outputs = [head.forward(h_q, h_kv, mask, c) for head, c in zip(self.heads, caches, strict=True)]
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

    def forward(self, h: Tensor, mask: np.ndarray, cache: list[KVCache] | None = None) -> Tensor:
        h_tilde = self.ln1.forward(h)
        r = h + self.attn.forward(h_tilde, h_tilde, mask, cache)
        f = self.ffn2.forward(relu(self.ffn1.forward(self.ln2.forward(r))))
        return r + f


class CrossAttentionBlock(Module):
    ln1: LayerNorm
    self_attn: MultiHeadAttention
    ln2: LayerNorm
    cross_attn: MultiHeadAttention
    ln3: LayerNorm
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
        self.self_attn = MultiHeadAttention(d_model, n_heads, d_k, d_v, rng)
        self.ln2 = LayerNorm(d_model)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, d_k, d_v, rng)
        self.ln3 = LayerNorm(d_model)
        self.ffn1 = Linear(d_model, d_ff, rng=rng)
        self.ffn2 = Linear(d_ff, d_model, rng=rng)

    def forward(self, h: Tensor, memory: Tensor, self_mask: np.ndarray, memory_mask: np.ndarray) -> Tensor:
        h_tilde = self.ln1.forward(h)
        r1 = h + self.self_attn.forward(h_tilde, h_tilde, self_mask)
        r2 = r1 + self.cross_attn.forward(self.ln2.forward(r1), memory, memory_mask)
        f = self.ffn2.forward(relu(self.ffn1.forward(self.ln3.forward(r2))))
        return r2 + f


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

    def new_cache(self) -> list[list[KVCache]]:
        """層ごと・ヘッドごとの空のKVキャッシュ"""
        return [[KVCache() for _ in block.attn.heads] for block in self.blocks]

    def forward(self, input_ids: np.ndarray, cache: list[list[KVCache]] | None = None) -> Tensor:
        """`cache`を渡すと、`input_ids`をキャッシュ済みの位置の続きとして扱い、各ヘッドのキーと値をキャッシュに積む"""
        past_len = 0 if cache is None else len(cache[0][0])
        mask = causal_mask(input_ids.shape[-1], past_len)
        h = self.embedding.forward(input_ids, past_len)
        caches = cache if cache is not None else [None] * len(self.blocks)
        for block, c in zip(self.blocks, caches, strict=True):
            h = block.forward(h, mask, c)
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


class EncoderDecoder(Module):
    encoder: Encoder
    embedding: Embedding
    blocks: list[CrossAttentionBlock]
    ln_fin: LayerNorm
    to_logits: Linear

    def __init__(
        self,
        vocab_size: int,
        pad_id: int,
        src_seq_len: int,
        tgt_seq_len: int,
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
        self.encoder = Encoder(vocab_size, pad_id, src_seq_len, d_model, n_heads, d_k, d_v, d_ff, n_layers, rng)
        self.embedding = Embedding(vocab_size, tgt_seq_len, d_model, rng)
        self.blocks = [CrossAttentionBlock(d_model, n_heads, d_k, d_v, d_ff, rng) for _ in range(n_layers)]
        self.ln_fin = LayerNorm(d_model)
        self.to_logits = Linear(d_model, vocab_size, rng=rng)

    def encode(self, src_ids: np.ndarray) -> tuple[Tensor, np.ndarray]:
        return self.encoder.forward(src_ids), padding_mask(src_ids, self.encoder.pad_id)

    def decode(self, tgt_ids: np.ndarray, memory: Tensor, memory_mask: np.ndarray) -> Tensor:
        self_mask = causal_mask(tgt_ids.shape[-1])
        h = self.embedding.forward(tgt_ids)
        for block in self.blocks:
            h = block.forward(h, memory, self_mask, memory_mask)
        return self.to_logits.forward(self.ln_fin.forward(h))

    def forward(self, src_ids: np.ndarray, tgt_ids: np.ndarray) -> Tensor:
        return self.decode(tgt_ids, *self.encode(src_ids))
