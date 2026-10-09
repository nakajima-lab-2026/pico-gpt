from __future__ import annotations

import numpy as np

from lib.functional import relu, softmax
from lib.nn import ColumnLinear, Module, NonBiasedLinear
from lib.tensor import Parameter, Tensor

# 基準: https://njimamath.github.io/Lectures/miscellany/transformer/transformer.html
# 以下の節番号はこの公開教材を指す。同梱TeXの節・行番号は実装の基準にしない。
# 各位置のベクトルを列に置く: 1文は (d, T)、複数文は (M, d, T)。T = N - 1。
# 文をまとめる軸Mを追加しても、各文の式・因果マスク・共有パラメータは変わらない。


class Embedding(Module):
    """教材2.1: x_i = E δ(w_i) + p_i。IDは整数ndarray、出力は列ベクトル。"""

    tok_emb: Parameter  # E: (d, K)。第a列が単語aの埋め込み。
    pos_emb: Parameter  # P: (d, T)。第i列が位置iの埋め込み。

    def __init__(
        self,
        vocab_size: int,
        seq_len: int,
        d_model: int,
        rng: np.random.Generator | None = None,
    ) -> None:
        if rng is None:
            rng = np.random.default_rng()
        self.tok_emb = Parameter(rng.normal(0.0, 0.02, size=(d_model, vocab_size)))
        self.pos_emb = Parameter(rng.normal(0.0, 0.02, size=(d_model, seq_len)))

    def forward(self, input_ids: np.ndarray) -> Tensor:
        if input_ids.ndim not in (1, 2):
            raise ValueError("input_ids must have shape (T,) or (M, T)")
        seq_len = input_ids.shape[-1]
        if not 0 < seq_len <= self.pos_emb.shape[-1]:
            raise ValueError("input length must be between 1 and the position embedding length")
        # δ(a)はa成分だけ1なので E δ(a) = E[:, a]。one-hot行列を作らず同じ列を引く。
        # 同じIDが複数回現れたとき、Tensor.__getitem__はその列の勾配を加算する。
        tok = self.tok_emb[:, input_ids]  # 1文: (d,T)、複数文: (d,M,T)
        if input_ids.ndim == 2:
            tok = tok.transpose(1, 0, 2)  # 文の軸を先頭にするだけ。各位置は引き続き列。
        pos = self.pos_emb[:, :seq_len]  # (d,T)。同じ位置ベクトルを全ての文に加える。
        return tok + pos  # (d,T) または (M,d,T)


class LayerNorm(Module):
    """教材2.3: LN_{γ,β}(z_i)。各列のd成分で平均・分散を計算する。"""

    gamma: Parameter  # γ ∈ R^d
    beta: Parameter  # β ∈ R^d

    def __init__(self, d_model: int, eps: float = 1e-5) -> None:
        self.gamma = Parameter(np.ones(d_model))
        self.beta = Parameter(np.zeros(d_model))
        self.eps = eps  # ε > 0: 定数列でも0除算を防ぐ。従来の値を維持する。

    def forward(self, z: Tensor) -> Tensor:
        # z: (...,d,T)。axis=-2は特徴d。位置T・文Mを混ぜて正規化しない。
        mu = z.mean(axis=-2, keepdims=True)  # μ_i = (1/d) Σ_c z_ci: (...,1,T)
        var = ((z - mu) ** 2).mean(axis=-2, keepdims=True)  # σ_i²: (...,1,T)
        z_hat = (z - mu) / (var + self.eps).sqrt()  # ẑ_i: (...,d,T)
        return self.gamma.reshape(-1, 1) * z_hat + self.beta.reshape(-1, 1)


def causal_mask(seq_len: int) -> np.ndarray:
    """教材2.4: M_ij = 0 (j≤i), -∞ (j>i)。行iはquery、列jはkeyの位置。"""
    return np.triu(np.full((seq_len, seq_len), -np.inf), k=1)


class Attention(Module):
    """教材2.5.1–2.5.2 / 2.7.1: 1ヘッドの q,k,v → c_ij → α_ij → o_i。"""

    W_q: NonBiasedLinear  # W_Q: (d_k,d)。各ヘッド固有の行列。まとめた横並び重みではない。
    W_k: NonBiasedLinear  # W_K: (d_k,d)
    W_v: NonBiasedLinear  # W_V: (d_v,d)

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
        self.W_q = NonBiasedLinear(d_model, d_k, rng)
        self.W_k = NonBiasedLinear(d_model, d_k, rng)
        self.W_v = NonBiasedLinear(d_model, d_v, rng)

    def forward(self, h_tilde: Tensor) -> Tensor:
        # 入力 h̃: (...,d,T)。左から重みを掛け、q_i,k_i,v_iをそれぞれ列に得る。
        q = self.W_q.forward(h_tilde)  # W_Q h̃: (...,d_k,T)
        k = self.W_k.forward(h_tilde)  # W_K h̃: (...,d_k,T)
        v = self.W_v.forward(h_tilde)  # W_V h̃: (...,d_v,T)
        # QᵀKの(i,j)成分が q_iᵀ k_j。特徴ベクトルが列でもスコアはquery行・key列。
        scores = q.swapaxes(-1, -2) @ k / float(np.sqrt(self.d_k))
        scores = scores + Tensor(causal_mask(h_tilde.shape[-1]))  # c_ij: (...,T,T)
        attn = softmax(scores, axis=-1)  # α_ij: keyの位置jについて正規化。未来の重みは0。
        # (V αᵀ)[:,i] = Σ_j v_j α_ij。αを転置する理由は出力o_iも列に置くため。
        return v @ attn.swapaxes(-1, -2)  # (...,d_v,T)


class MultiHeadAttention(Module):
    """教材2.5 / 2.7: H個のAttentionの出力列を縦に連結し、a_i = W_O o_i。"""

    heads: list[Attention]
    W_o: NonBiasedLinear  # W_O: (d,H·d_v)。教材どおりバイアスなし。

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
        self.W_o = NonBiasedLinear(n_heads * d_v, d_model, rng)

    def forward(self, h_tilde: Tensor) -> Tensor:
        # 各ヘッドは同じ入力を独立のW_Q/W_K/W_Vで処理する。
        outputs = [head.forward(h_tilde) for head in self.heads]  # H個の (...,d_v,T)
        o = Tensor.concatenate(outputs, axis=-2)  # o_i = concat(o_i^(1),...,o_i^(H)): (...,H·d_v,T)
        return self.W_o.forward(o)  # a_i = W_O o_i: (...,d,T)。残差はBlockが加える。


class Block(Module):
    """教材2.5–2.8: Pre-LNのTransformerブロック。正規化 → 変換 → 残差を2回行う。"""

    ln1: LayerNorm  # LN^(ℓ,1)
    attn: MultiHeadAttention
    ln2: LayerNorm  # LN^(ℓ,2)
    ffn1: ColumnLinear  # W_1: (d_ff,d)、b_1: (d_ff,)
    ffn2: ColumnLinear  # W_2: (d,d_ff)、b_2: (d,)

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
        self.ffn1 = ColumnLinear(d_model, d_ff, rng)
        self.ffn2 = ColumnLinear(d_ff, d_model, rng)

    def forward(self, h: Tensor) -> Tensor:
        # 教材2.5/2.7: h̃_i = LN^(ℓ,1)(h_i)、r_i = h_i + a_i。
        r = h + self.attn.forward(self.ln1.forward(h))
        # 教材2.6/2.8: r̃_i = LN^(ℓ,2)(r_i)、f_i = W_2 ReLU(W_1 r̃_i + b_1) + b_2。
        f = self.ffn2.forward(relu(self.ffn1.forward(self.ln2.forward(r))))
        return r + f  # h_i^(ℓ) = r_i + f_i。列shape (...,d,T)を維持する。


class Decoder(Module):
    """教材2: 2ブロックの因果Decoder。ID (...,T) → 列ロジット (...,K,T)。"""

    embedding: Embedding
    blocks: list[Block]
    ln_fin: LayerNorm  # LN^(final)
    to_logits: ColumnLinear  # U: (K,d)、b: (K,)。出力バイアスは教材2.9にあるため残す。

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
        self.to_logits = ColumnLinear(d_model, vocab_size, rng)

    def forward(self, input_ids: np.ndarray) -> Tensor:
        h = self.embedding.forward(input_ids)  # 教材2.1: h_i^(0) = E δ(w_i) + p_i。
        for block in self.blocks:  # 教材2.5–2.8: ℓ = 1,2。
            h = block.forward(h)
        g = self.ln_fin.forward(h)  # 教材2.9: g_i = LN^(final)(h_i^(2))。
        return self.to_logits.forward(g)  # ℓ_i = U g_i + b: (...,K,T)。第i列は第i+1単語を予測。
