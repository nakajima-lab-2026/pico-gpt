from __future__ import annotations

import numpy as np

from lib.functional import relu, softmax
from lib.nn import Linear, Module
from lib.tensor import Parameter, Tensor


class Embedding(Module):
    """refs/math_in_transformer.tex 2.1: x_i = E δ(w_i) + p_i (tex:350)"""

    tok_emb: Parameter  # ノートの E (tex:147) の転置。行 = 単語
    pos_emb: Parameter  # ノートの P (tex:147) の転置。行 = 位置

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
        tok = self.tok_emb[input_ids]  # E δ(w_i): 表から行を引く (tex:343)
        pos = self.pos_emb[: len(input_ids)]  # p_1 .. p_T (tex:347)
        return tok + pos


class LayerNorm(Module):
    """refs/math_in_transformer.tex 1.2: LN_{γ,β}(z) (tex:244-260)。1 位置の d 成分ごとに正規化する"""

    gamma: Parameter  # ノートの γ (tex:158)
    beta: Parameter  # ノートの β (tex:158)

    def __init__(self, d_model: int, eps: float = 1e-5) -> None:
        self.gamma = Parameter(np.ones(d_model))  # 初期値 1: 掛けても変わらない
        self.beta = Parameter(np.zeros(d_model))  # 初期値 0: 足しても変わらない
        self.eps = eps  # ノートの ε (tex:109)。値の指定はないので PyTorch の既定値

    def forward(self, z: Tensor) -> Tensor:
        # z の形は (T, d)。行 = 位置なので、平均と分散は行ごと (axis=-1) にとる (tex:244)
        mu = z.mean(axis=-1, keepdims=True)  # μ(z) (tex:248)。形 (T, 1)
        var = ((z - mu) ** 2).mean(axis=-1, keepdims=True)  # σ²(z) (tex:250)。形 (T, 1)
        z_hat = (z - mu) / (var + self.eps).sqrt()  # ẑ (tex:255)。形 (T, d)
        return self.gamma * z_hat + self.beta  # γ ẑ + β (tex:257)。形 (T, d)


def causal_mask(seq_len: int) -> np.ndarray:
    """因果マスク M (tex:364-375)。j <= i は 0、j > i (未来) は -∞。行 i = 見る側、列 j = 見られる側"""
    return np.triu(np.full((seq_len, seq_len), -np.inf), k=1)


class CausalSelfAttention(Module):
    """refs/math_in_transformer.tex 2.4: 因果的多頭自己注意 (tex:397-463)。a_i を返す（残差は Block で足す）"""

    W_q: Linear  # W_Q^(ℓ,1..H) (tex:141) を H 個横に並べて転置したもの。重み (d, H·d_k)
    W_k: Linear  # W_K^(ℓ,1..H) (tex:141)。重み (d, H·d_k)
    W_v: Linear  # W_V^(ℓ,1..H) (tex:142)。重み (d, H·d_v)
    W_o: Linear  # W_O^(ℓ) (tex:144) の転置。重み (H·d_v, d)

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_k: int,
        d_v: int,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.n_heads = n_heads  # ノートの H
        self.d_k = d_k
        self.d_v = d_v
        # Linear はバイアス付き。ノートにない b_Q, b_K, b_V, b_O が付く（決定済み。b = 0 を含む）
        self.W_q = Linear(d_model, n_heads * d_k, rng)
        self.W_k = Linear(d_model, n_heads * d_k, rng)
        self.W_v = Linear(d_model, n_heads * d_v, rng)
        self.W_o = Linear(n_heads * d_v, d_model, rng)

    def forward(self, h_tilde: Tensor) -> Tensor:
        seq_len = h_tilde.shape[0]
        H, d_k, d_v = self.n_heads, self.d_k, self.d_v

        # ① クエリ・キー・値 (tex:399-408)。(T, H·d_k) → (T, H, d_k) → (H, T, d_k): i 行目が q_i
        q = self.W_q.forward(h_tilde).reshape(seq_len, H, d_k).transpose(1, 0, 2)
        k = self.W_k.forward(h_tilde).reshape(seq_len, H, d_k).transpose(1, 0, 2)
        v = self.W_v.forward(h_tilde).reshape(seq_len, H, d_v).transpose(1, 0, 2)

        # ② マスク付きスコア c_ij = q_i^T k_j / √d_k + M_ij (tex:412-424)。形 (H, T, T)
        scores = q @ k.swapaxes(-1, -2) / float(np.sqrt(d_k)) + Tensor(causal_mask(seq_len))

        # ③ アテンション重み α_ij (tex:426-437)。行ごとに softmax。未来は exp(-∞) = 0
        attn = softmax(scores, axis=-1)

        # ④ ヘッドごとの出力 o_i = Σ_j α_ij v_j (tex:440-447)。形 (H, T, d_v)
        o = attn @ v

        # ⑤ ヘッドの連結 concat(o_i^(1), ..., o_i^(H)) (tex:449-460)。(H, T, d_v) → (T, H, d_v) → (T, H·d_v)
        o = o.transpose(1, 0, 2).reshape(seq_len, H * d_v)

        # ⑥ 出力射影 a_i = W_O o_i (tex:462-463)。形 (T, d)
        return self.W_o.forward(o)


class Block(Module):
    """refs/math_in_transformer.tex 2.4-2.5: Transformer ブロック ℓ（Pre-LN、図 tex:297-312）"""

    ln1: LayerNorm  # LN^(ℓ,1) (tex:390)
    attn: CausalSelfAttention
    ln2: LayerNorm  # LN^(ℓ,2) (tex:472)
    ffn1: Linear  # W_1^(ℓ), b_1^(ℓ) (tex:151-152) の W_1 は転置。重み (d, d_ff)
    ffn2: Linear  # W_2^(ℓ), b_2^(ℓ) (tex:153-154) の W_2 は転置。重み (d_ff, d)

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_k: int,
        d_v: int,
        d_ff: int,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.ln1 = LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, d_k, d_v, rng)
        self.ln2 = LayerNorm(d_model)
        self.ffn1 = Linear(d_model, d_ff, rng)
        self.ffn2 = Linear(d_ff, d_model, rng)

    def forward(self, h: Tensor) -> Tensor:
        # 注意の前に正規化し (tex:386-394)、残差で h を足す r_i = h_i + a_i (tex:464)
        r = h + self.attn.forward(self.ln1.forward(h))
        # FFN の前に正規化し (tex:468-476)、f_i = W_2 ReLU(W_1 r̃_i + b_1) + b_2 (tex:480-495)
        f = self.ffn2.forward(relu(self.ffn1.forward(self.ln2.forward(r))))
        # 残差で r を足す h_i = r_i + f_i (tex:497-498)。形は (T, d) のまま
        return r + f


class Decoder(Module):
    """refs/math_in_transformer.tex 2 章: 次単語予測のための L 層因果 Transformer（図 tex:286-296）"""

    embedding: Embedding
    blocks: list[Block]
    ln_fin: LayerNorm  # LN^(fin) (tex:505)
    to_logits: Linear  # 語彙への線形写像 U, b (tex:164)。U は転置。重み (d, K)

    def __init__(
        self,
        vocab_size: int,
        seq_len: int,
        d_model: int,
        n_heads: int,
        d_k: int,
        d_v: int,
        d_ff: int,
        n_layers: int = 2,  # ノートの L = 2 (tex:106)
        rng: np.random.Generator | None = None,
    ) -> None:
        if rng is None:
            rng = np.random.default_rng()
        self.embedding = Embedding(vocab_size, seq_len, d_model, rng)
        self.blocks = [Block(d_model, n_heads, d_k, d_v, d_ff, rng) for _ in range(n_layers)]
        self.ln_fin = LayerNorm(d_model)
        self.to_logits = Linear(d_model, vocab_size, rng)

    def forward(self, input_ids: np.ndarray) -> Tensor:
        h = self.embedding.forward(input_ids)  # h^(0)_i = x_i (tex:350, 385)。形 (T, d)
        for block in self.blocks:  # ブロック ℓ = 1, ..., L
            h = block.forward(h)
        g = self.ln_fin.forward(h)  # g_i = LN^(fin)(h^(L)_i) (tex:501-509)
        return self.to_logits.forward(g)  # ロジット ℓ_i = U g_i + b (tex:511-512)。形 (T, K)
