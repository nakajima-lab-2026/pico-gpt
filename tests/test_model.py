from __future__ import annotations

import numpy as np
import torch

from lib.functional import cross_entropy
from lib.model import Block, CausalSelfAttention, Decoder, Embedding, LayerNorm, causal_mask
from lib.tensor import Parameter, Tensor


class TestEmbedding:
    def test_shapes(self) -> None:
        emb = Embedding(vocab_size=5, seq_len=3, d_model=4, rng=np.random.default_rng(0))
        input_ids = np.array([2, 0, 1])

        assert emb.tok_emb.shape == (5, 4)
        assert emb.pos_emb.shape == (3, 4)
        assert input_ids.shape == (3,)
        assert emb.forward(input_ids).shape == (3, 4)

    def test_shorter_prefix_is_allowed(self) -> None:
        emb = Embedding(vocab_size=5, seq_len=3, d_model=4, rng=np.random.default_rng(0))
        assert emb.forward(np.array([2, 0])).shape == (2, 4)

    def test_parameters_are_collected(self) -> None:
        emb = Embedding(vocab_size=5, seq_len=3, d_model=4, rng=np.random.default_rng(0))
        assert len(emb.parameters()) == 2

    def test_matches_torch_with_repeated_ids(self) -> None:
        emb = Embedding(vocab_size=5, seq_len=4, d_model=3, rng=np.random.default_rng(0))
        input_ids = np.array([2, 0, 1, 2])  # 2 が2回出る: 勾配が足し合わさることを確かめる

        x = emb.forward(input_ids)
        (x**2).sum().backward()

        tok_torch = torch.tensor(emb.tok_emb.data, requires_grad=True)
        pos_torch = torch.tensor(emb.pos_emb.data, requires_grad=True)
        x_torch = torch.nn.functional.embedding(torch.tensor(input_ids), tok_torch) + pos_torch[: len(input_ids)]
        (x_torch**2).sum().backward()

        assert tok_torch.grad is not None and pos_torch.grad is not None
        np.testing.assert_allclose(x.data, x_torch.detach().numpy(), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(emb.tok_emb.grad, tok_torch.grad.numpy(), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(emb.pos_emb.grad, pos_torch.grad.numpy(), rtol=1e-5, atol=1e-5)


class TestLayerNorm:
    def test_shapes(self) -> None:
        ln = LayerNorm(d_model=4)
        assert ln.gamma.shape == (4,)
        assert ln.beta.shape == (4,)
        assert ln.forward(Tensor(np.zeros((3, 4)))).shape == (3, 4)

    def test_note_example(self) -> None:
        # 前回の説明ページの例: z = (1, 2, 3, 6) と、全成分が等しい (5, 5, 5, 5)
        ln = LayerNorm(d_model=4)
        out = ln.forward(Tensor(np.array([[1.0, 2.0, 3.0, 6.0], [5.0, 5.0, 5.0, 5.0]])))

        np.testing.assert_allclose(out.data[0], [-1.069, -0.535, 0.0, 1.604], atol=1e-3)
        np.testing.assert_allclose(out.data[1], [0.0, 0.0, 0.0, 0.0], atol=1e-6)  # ε で 0 割りにならない (tex:252)
        # tex:264-270 の性質: 平均 0、2 乗平均 σ²/(σ²+ε)
        np.testing.assert_allclose(out.data[0].mean(), 0.0, atol=1e-6)
        np.testing.assert_allclose((out.data[0] ** 2).mean(), 3.5 / (3.5 + 1e-5), rtol=1e-5)

    def test_matches_torch(self) -> None:
        rng = np.random.default_rng(0)
        ln = LayerNorm(d_model=5)
        ln.gamma.data = rng.normal(size=5).astype(np.float32)  # 初期値のままだと γ, β の勾配を確かめにくい
        ln.beta.data = rng.normal(size=5).astype(np.float32)
        z = Tensor(rng.normal(size=(3, 5)))
        w = rng.normal(size=(3, 5)).astype(np.float32)  # 出力の和だけだと勾配がほぼ 0 になるので重みを掛ける

        (ln.forward(z) * Tensor(w)).sum().backward()

        z_t = torch.tensor(z.data, requires_grad=True)
        gamma_t = torch.tensor(ln.gamma.data, requires_grad=True)
        beta_t = torch.tensor(ln.beta.data, requires_grad=True)
        out_t = torch.nn.functional.layer_norm(z_t, (5,), gamma_t, beta_t, eps=1e-5)
        (out_t * torch.tensor(w)).sum().backward()

        assert z_t.grad is not None and gamma_t.grad is not None and beta_t.grad is not None
        np.testing.assert_allclose(ln.forward(z).data, out_t.detach().numpy(), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(z.grad, z_t.grad.numpy(), rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(ln.gamma.grad, gamma_t.grad.numpy(), rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(ln.beta.grad, beta_t.grad.numpy(), rtol=1e-4, atol=1e-5)


def _torch_param(p: Tensor) -> torch.Tensor:
    return torch.tensor(p.data, requires_grad=True)


def _torch_linear(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return x @ w + b  # lib/nn.py の Linear と同じ向き (x @ weight + bias)


def _torch_attention(h: torch.Tensor, ps: list[torch.Tensor], n_heads: int, d_k: int, d_v: int) -> torch.Tensor:
    # 比べる相手は torch の scaled_dot_product_attention（因果マスク付き）。自前の式を写したものではない
    wq, bq, wk, bk, wv, bv, wo, bo = ps
    seq_len = h.shape[0]
    q = _torch_linear(h, wq, bq).reshape(seq_len, n_heads, d_k).transpose(0, 1)
    k = _torch_linear(h, wk, bk).reshape(seq_len, n_heads, d_k).transpose(0, 1)
    v = _torch_linear(h, wv, bv).reshape(seq_len, n_heads, d_v).transpose(0, 1)
    o = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
    return _torch_linear(o.transpose(0, 1).reshape(seq_len, n_heads * d_v), wo, bo)


def _attention_params(attn: CausalSelfAttention) -> list[Tensor]:
    return [
        attn.W_q.weight,
        attn.W_q.bias,
        attn.W_k.weight,
        attn.W_k.bias,
        attn.W_v.weight,
        attn.W_v.bias,
        attn.W_o.weight,
        attn.W_o.bias,
    ]


class TestCausalMask:
    def test_note_definition(self) -> None:
        m = causal_mask(3)
        assert m.shape == (3, 3)
        assert np.all(np.tril(m) == 0)  # j <= i は 0
        assert np.all(m[np.triu_indices(3, k=1)] == -np.inf)  # j > i は -∞


class TestCausalSelfAttention:
    def test_shapes(self) -> None:
        attn = CausalSelfAttention(d_model=8, n_heads=2, d_k=3, d_v=5, rng=np.random.default_rng(0))
        assert attn.W_q.weight.shape == (8, 6)
        assert attn.W_v.weight.shape == (8, 10)
        assert attn.W_o.weight.shape == (10, 8)
        assert attn.forward(Tensor(np.zeros((4, 8)))).shape == (4, 8)
        assert len(attn.parameters()) == 8  # 重み 4 つ + バイアス 4 つ

    def test_does_not_look_at_the_future(self) -> None:
        # tex:378-381: 位置 i の出力は位置 1..i だけで決まる。後ろを変えても前は変わらない
        rng = np.random.default_rng(0)
        attn = CausalSelfAttention(d_model=8, n_heads=2, d_k=3, d_v=5, rng=rng)
        h = rng.normal(size=(5, 8))
        h_changed = h.copy()
        h_changed[3:] = rng.normal(size=(2, 8))

        out = attn.forward(Tensor(h)).data
        out_changed = attn.forward(Tensor(h_changed)).data

        np.testing.assert_allclose(out[:3], out_changed[:3], rtol=1e-6, atol=1e-6)
        assert not np.allclose(out[3:], out_changed[3:])

    def test_matches_torch(self) -> None:
        rng = np.random.default_rng(0)
        attn = CausalSelfAttention(d_model=8, n_heads=2, d_k=3, d_v=5, rng=rng)
        for p in [attn.W_q.bias, attn.W_k.bias, attn.W_v.bias, attn.W_o.bias]:
            p.data = rng.normal(size=p.shape).astype(np.float32)  # 初期値 0 のままだとバイアスの確認にならない
        h = Tensor(rng.normal(size=(5, 8)))
        w = rng.normal(size=(5, 8)).astype(np.float32)

        out = attn.forward(h)
        (out * Tensor(w)).sum().backward()

        h_t = torch.tensor(h.data, requires_grad=True)
        ps_t = [_torch_param(p) for p in _attention_params(attn)]
        out_t = _torch_attention(h_t, ps_t, n_heads=2, d_k=3, d_v=5)
        (out_t * torch.tensor(w)).sum().backward()

        np.testing.assert_allclose(out.data, out_t.detach().numpy(), rtol=1e-4, atol=1e-5)
        assert h_t.grad is not None
        np.testing.assert_allclose(h.grad, h_t.grad.numpy(), rtol=1e-4, atol=1e-5)
        for p, p_t in zip(_attention_params(attn), ps_t, strict=True):
            assert p_t.grad is not None
            np.testing.assert_allclose(p.grad, p_t.grad.numpy(), rtol=1e-4, atol=1e-5)


def _torch_block(h: torch.Tensor, block: Block, t: dict[int, torch.Tensor]) -> torch.Tensor:
    # torch の関数で同じブロックを組む。t は「lib の Parameter の id → 同じ値の torch テンソル」
    def ln(z: torch.Tensor, m: LayerNorm) -> torch.Tensor:
        return torch.nn.functional.layer_norm(z, (z.shape[-1],), t[id(m.gamma)], t[id(m.beta)], eps=m.eps)

    a = block.attn
    ps = [t[id(p)] for p in _attention_params(a)]
    r = h + _torch_attention(ln(h, block.ln1), ps, a.n_heads, a.d_k, a.d_v)
    hidden = torch.relu(_torch_linear(ln(r, block.ln2), t[id(block.ffn1.weight)], t[id(block.ffn1.bias)]))
    return r + _torch_linear(hidden, t[id(block.ffn2.weight)], t[id(block.ffn2.bias)])


def _randomize(params: list[Parameter], rng: np.random.Generator) -> None:
    # γ = 1、β = 0、バイアス = 0 の初期値のままだと、それらの勾配の確認にならない
    for p in params:
        p.data = (p.data + 0.1 * rng.normal(size=p.shape)).astype(np.float32)


class TestBlock:
    def test_shapes(self) -> None:
        block = Block(d_model=8, n_heads=2, d_k=4, d_v=4, d_ff=16, rng=np.random.default_rng(0))
        assert block.ffn1.weight.shape == (8, 16)
        assert block.ffn2.weight.shape == (16, 8)
        assert block.forward(Tensor(np.zeros((5, 8)))).shape == (5, 8)
        assert len(block.parameters()) == 16  # LN 2 組 (4) + 注意 (8) + FFN (4)

    def test_matches_torch(self) -> None:
        rng = np.random.default_rng(0)
        block = Block(d_model=8, n_heads=2, d_k=4, d_v=4, d_ff=16, rng=rng)
        _randomize(block.parameters(), rng)
        h = Tensor(rng.normal(size=(5, 8)))
        w = rng.normal(size=(5, 8)).astype(np.float32)

        out = block.forward(h)
        (out * Tensor(w)).sum().backward()

        t = {id(p): _torch_param(p) for p in block.parameters()}
        h_t = torch.tensor(h.data, requires_grad=True)
        out_t = _torch_block(h_t, block, t)
        (out_t * torch.tensor(w)).sum().backward()

        np.testing.assert_allclose(out.data, out_t.detach().numpy(), rtol=1e-4, atol=1e-5)
        assert h_t.grad is not None
        np.testing.assert_allclose(h.grad, h_t.grad.numpy(), rtol=1e-4, atol=1e-5)
        for p in block.parameters():
            grad_t = t[id(p)].grad
            assert grad_t is not None
            np.testing.assert_allclose(p.grad, grad_t.numpy(), rtol=1e-4, atol=1e-5)


class TestDecoder:
    def _decoder(self, rng: np.random.Generator) -> Decoder:
        return Decoder(vocab_size=7, seq_len=5, d_model=8, n_heads=2, d_k=4, d_v=4, d_ff=16, rng=rng)

    def test_shapes(self) -> None:
        decoder = self._decoder(np.random.default_rng(0))
        assert len(decoder.blocks) == 2  # ノートの L = 2
        assert decoder.to_logits.weight.shape == (8, 7)
        assert decoder.forward(np.array([1, 0, 3, 6, 2])).shape == (5, 7)  # (T, K)
        assert len(decoder.parameters()) == 38  # 埋め込み 2 + ブロック 16 × 2 + 最終 LN 2 + 線形写像 2

    def test_does_not_look_at_the_future(self) -> None:
        decoder = self._decoder(np.random.default_rng(0))
        logits = decoder.forward(np.array([1, 0, 3, 6, 2])).data
        logits_changed = decoder.forward(np.array([1, 0, 3, 4, 5])).data  # 位置 3, 4 だけ変える

        np.testing.assert_allclose(logits[:3], logits_changed[:3], rtol=1e-6, atol=1e-6)
        assert not np.allclose(logits[3:], logits_changed[3:])

    def test_loss_and_grads_match_torch(self) -> None:
        rng = np.random.default_rng(0)
        decoder = self._decoder(rng)
        _randomize(decoder.parameters(), rng)
        input_ids = np.array([1, 0, 3, 6, 2])
        targets = np.array([0, 3, 6, 2, 5])

        loss = cross_entropy(decoder.forward(input_ids), targets)  # 平均（決定済み）
        loss.backward()

        t = {id(p): _torch_param(p) for p in decoder.parameters()}
        emb = decoder.embedding
        h_t = t[id(emb.tok_emb)][torch.tensor(input_ids)] + t[id(emb.pos_emb)][: len(input_ids)]
        for block in decoder.blocks:
            h_t = _torch_block(h_t, block, t)
        ln = decoder.ln_fin
        g_t = torch.nn.functional.layer_norm(h_t, (8,), t[id(ln.gamma)], t[id(ln.beta)], eps=ln.eps)
        logits_t = _torch_linear(g_t, t[id(decoder.to_logits.weight)], t[id(decoder.to_logits.bias)])
        loss_t = torch.nn.functional.cross_entropy(logits_t, torch.tensor(targets))
        loss_t.backward()

        np.testing.assert_allclose(loss.data, loss_t.item(), rtol=1e-5)
        for p in decoder.parameters():
            grad_t = t[id(p)].grad
            assert grad_t is not None
            np.testing.assert_allclose(p.grad, grad_t.numpy(), rtol=1e-4, atol=1e-5)
