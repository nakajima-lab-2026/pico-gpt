from __future__ import annotations

import numpy as np
import pytest
import torch

from lib.functional import cross_entropy
from lib.model import Attention, Block, Decoder, Embedding, LayerNorm, MultiHeadAttention, causal_mask
from lib.tensor import Parameter, Tensor


class TestEmbedding:
    def test_shapes(self) -> None:
        emb = Embedding(vocab_size=5, seq_len=3, d_model=4, rng=np.random.default_rng(0))
        ids = np.array([2, 0, 1])
        assert emb.tok_emb.shape == (4, 5)  # 教材1.1: E ∈ R^(d×K)
        assert emb.pos_emb.shape == (4, 3)  # P ∈ R^(d×T)
        assert emb.forward(ids).shape == (4, 3)
        assert emb.forward(np.stack([ids, ids])).shape == (2, 4, 3)

    def test_shorter_prefix_is_allowed(self) -> None:
        emb = Embedding(vocab_size=5, seq_len=3, d_model=4, rng=np.random.default_rng(0))
        assert emb.forward(np.array([2, 0])).shape == (4, 2)
        assert emb.forward(np.array([[2, 0]])).shape == (1, 4, 2)

    @pytest.mark.parametrize("ids", [np.array([], dtype=int), np.array([0, 1, 2, 3]), np.zeros((1, 1, 1), dtype=int)])
    def test_invalid_sequence_shape(self, ids: np.ndarray) -> None:
        with pytest.raises(ValueError):
            Embedding(5, 3, 4).forward(ids)

    def test_parameters_are_collected(self) -> None:
        assert len(Embedding(5, 3, 4).parameters()) == 2

    @pytest.mark.parametrize("batched", [False, True])
    def test_one_hot_and_column_lookup_values_and_grads(self, batched: bool) -> None:
        # 教材2.1: Eδ(a) = E[:,a]。同じIDの複数出現と文をまたぐ共有勾配も確認する。
        rng = np.random.default_rng(0)
        emb = Embedding(5, 4, 3, rng)
        ids = np.array([[2, 0, 1, 2], [2, 1, 4, 2]]) if batched else np.array([2, 0, 1, 2])
        lookup = emb.forward(ids)
        e = Parameter(emb.tok_emb.data.copy())
        p = Parameter(emb.pos_emb.data.copy())
        delta = Tensor(np.eye(5)[ids].swapaxes(-1, -2))  # (...,K,T)
        one_hot = e @ delta + p
        weights = Tensor(rng.normal(size=lookup.shape))
        ((lookup * weights) ** 2).sum().backward()
        ((one_hot * weights) ** 2).sum().backward()
        np.testing.assert_allclose(lookup.data, one_hot.data, atol=1e-7)
        np.testing.assert_allclose(emb.tok_emb.grad, e.grad, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(emb.pos_emb.grad, p.grad, rtol=1e-5, atol=1e-6)

    def test_matches_torch_with_repeated_ids(self) -> None:
        emb = Embedding(5, 4, 3, np.random.default_rng(0))
        ids = np.array([2, 0, 1, 2])
        x = emb.forward(ids)
        (x**2).sum().backward()
        tok_t = torch.tensor(emb.tok_emb.data, requires_grad=True)
        pos_t = torch.tensor(emb.pos_emb.data, requires_grad=True)
        x_t = torch.nn.functional.embedding(torch.tensor(ids), tok_t.T).T + pos_t
        (x_t**2).sum().backward()
        assert tok_t.grad is not None and pos_t.grad is not None
        np.testing.assert_allclose(x.data, x_t.detach().numpy(), atol=1e-6)
        np.testing.assert_allclose(emb.tok_emb.grad, tok_t.grad.numpy(), atol=1e-6)
        np.testing.assert_allclose(emb.pos_emb.grad, pos_t.grad.numpy(), atol=1e-6)


class TestLayerNorm:
    def test_shapes(self) -> None:
        ln = LayerNorm(4)
        assert ln.gamma.shape == (4,)
        assert ln.beta.shape == (4,)
        assert ln.forward(Tensor(np.zeros((4, 3)))).shape == (4, 3)

    def test_note_example(self) -> None:
        ln = LayerNorm(4)
        out = ln.forward(Tensor(np.array([[1.0, 2.0, 3.0, 6.0], [5.0, 5.0, 5.0, 5.0]]).T))
        np.testing.assert_allclose(out.data[:, 0], [-1.069, -0.535, 0.0, 1.604], atol=1e-3)
        np.testing.assert_allclose(out.data[:, 1], 0.0, atol=1e-6)
        np.testing.assert_allclose(out.data[:, 0].mean(), 0.0, atol=1e-6)
        np.testing.assert_allclose((out.data[:, 0] ** 2).mean(), 3.5 / (3.5 + 1e-5), rtol=1e-5)

    @pytest.mark.parametrize("batched", [False, True])
    def test_matches_torch(self, batched: bool) -> None:
        rng = np.random.default_rng(0)
        ln = LayerNorm(5)
        _randomize(ln.parameters(), rng)
        z = Tensor(rng.normal(size=(2, 5, 3) if batched else (5, 3)))
        weights = rng.normal(size=z.shape).astype(np.float32)
        out = ln.forward(z)
        (out * Tensor(weights)).sum().backward()
        z_t = torch.tensor(z.data.swapaxes(-1, -2), requires_grad=True)
        gamma_t, beta_t = [_torch_param(p) for p in ln.parameters()]
        out_t = torch.nn.functional.layer_norm(z_t, (5,), gamma_t, beta_t, eps=ln.eps)
        (out_t * torch.tensor(weights.swapaxes(-1, -2))).sum().backward()
        assert z_t.grad is not None and gamma_t.grad is not None and beta_t.grad is not None
        np.testing.assert_allclose(out.data, out_t.detach().numpy().swapaxes(-1, -2), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(z.grad, z_t.grad.numpy().swapaxes(-1, -2), rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(ln.gamma.grad, gamma_t.grad.numpy(), rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(ln.beta.grad, beta_t.grad.numpy(), rtol=1e-4, atol=1e-5)


def _torch_param(p: Tensor) -> torch.Tensor:
    return torch.tensor(p.data, requires_grad=True)


def _torch_head(h: torch.Tensor, head: Attention, t: dict[int, torch.Tensor]) -> torch.Tensor:
    # 独立のPyTorch APIを使う。参照側だけ (...,T,d) の行形式に変換する。
    q, k, v = [torch.nn.functional.linear(h, t[id(m.weight)]) for m in (head.W_q, head.W_k, head.W_v)]
    return torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)


def _torch_attention(h: torch.Tensor, attn: MultiHeadAttention, t: dict[int, torch.Tensor]) -> torch.Tensor:
    o = torch.cat([_torch_head(h, head, t) for head in attn.heads], dim=-1)
    return torch.nn.functional.linear(o, t[id(attn.W_o.weight)])


def _assert_parameter_grads(params: list[Parameter], t: dict[int, torch.Tensor]) -> None:
    for p in params:
        grad_t = t[id(p)].grad
        assert grad_t is not None
        assert np.isfinite(p.grad).all()
        np.testing.assert_allclose(p.grad, grad_t.numpy(), rtol=1e-4, atol=1e-5)


def _randomize(params: list[Parameter], rng: np.random.Generator) -> None:
    # γ=1、β=0、b=0の初期状態だけに依存せず、保持したバイアスの寄与と勾配も検証する。
    for p in params:
        p.data = (p.data + 0.1 * rng.normal(size=p.shape)).astype(np.float32)


class TestCausalMask:
    def test_note_definition(self) -> None:
        m = causal_mask(3)
        assert m.shape == (3, 3)
        assert np.all(np.tril(m) == 0)
        assert np.all(m[np.triu_indices(3, k=1)] == -np.inf)


class TestAttention:
    def test_shapes_and_no_bias(self) -> None:
        a = Attention(8, 3, 5)
        assert a.W_q.weight.shape == a.W_k.weight.shape == (3, 8)
        assert a.W_v.weight.shape == (5, 8)
        assert a.forward(Tensor(np.zeros((8, 4)))).shape == (5, 4)
        assert len(a.parameters()) == 3
        assert all(not hasattr(m, "bias") for m in (a.W_q, a.W_k, a.W_v))

    def test_each_equation_matches_numpy(self) -> None:
        # 教材2.5のq,k,v,c_ij,α_ij,o_iを1位置ずつ独立に計算する。
        rng = np.random.default_rng(3)
        a = Attention(4, 2, 3, rng)
        h = rng.normal(size=(4, 4)).astype(np.float32)
        q, k, v = [m.weight.data @ h for m in (a.W_q, a.W_k, a.W_v)]
        expected = np.empty((3, 4), dtype=np.float32)
        for i in range(4):
            scores = np.array([q[:, i] @ k[:, j] / np.sqrt(2) for j in range(i + 1)])
            probs = np.exp(scores - scores.max())
            probs /= probs.sum()
            expected[:, i] = sum(probs[j] * v[:, j] for j in range(i + 1))
        np.testing.assert_allclose(a.forward(Tensor(h)).data, expected, rtol=1e-5, atol=1e-6)

    @pytest.mark.parametrize("batched", [False, True])
    def test_output_and_grads_match_torch(self, batched: bool) -> None:
        rng = np.random.default_rng(0)
        a = Attention(8, 3, 5, rng)
        h = Tensor(rng.normal(size=(2, 8, 4) if batched else (8, 4)))
        weights = rng.normal(size=h.shape[:-2] + (5, 4)).astype(np.float32)
        out = a.forward(h)
        (out * Tensor(weights)).sum().backward()
        t = {id(p): _torch_param(p) for p in a.parameters()}
        h_t = torch.tensor(h.data.swapaxes(-1, -2), requires_grad=True)
        out_t = _torch_head(h_t, a, t)
        (out_t * torch.tensor(weights.swapaxes(-1, -2))).sum().backward()
        np.testing.assert_allclose(out.data, out_t.detach().numpy().swapaxes(-1, -2), rtol=1e-4, atol=1e-5)
        assert h_t.grad is not None
        np.testing.assert_allclose(h.grad, h_t.grad.numpy().swapaxes(-1, -2), rtol=1e-4, atol=1e-5)
        _assert_parameter_grads(a.parameters(), t)


class TestMultiHeadAttention:
    def test_shapes(self) -> None:
        a = MultiHeadAttention(8, 4, 3, 5)
        assert len(a.heads) == 4
        assert a.W_o.weight.shape == (8, 20)
        assert not hasattr(a.W_o, "bias")
        assert a.forward(Tensor(np.zeros((8, 4)))).shape == (8, 4)
        assert len(a.parameters()) == 13  # 4ヘッド×Q/K/V + O
        assert len({id(p) for p in a.parameters()}) == 13

    def test_concatenation_order_and_projection(self) -> None:
        a = MultiHeadAttention(8, 4, 3, 5, np.random.default_rng(0))
        h = Tensor(np.random.default_rng(1).normal(size=(8, 4)))
        # 教材のconcatは各位置の出力ベクトルをhead1,2,3,4の順に縦積みする。
        o = np.concatenate([head.forward(h).data for head in a.heads], axis=0)
        np.testing.assert_allclose(a.forward(h).data, a.W_o.weight.data @ o, atol=1e-6)

    def test_does_not_look_at_the_future(self) -> None:
        rng = np.random.default_rng(0)
        a = MultiHeadAttention(8, 4, 3, 5, rng)
        h = rng.normal(size=(8, 5))
        changed = h.copy()
        changed[:, 3:] = rng.normal(size=(8, 2))
        out = a.forward(Tensor(h)).data
        out_changed = a.forward(Tensor(changed)).data
        np.testing.assert_allclose(out[:, :3], out_changed[:, :3], atol=1e-6)
        assert not np.allclose(out[:, 3:], out_changed[:, 3:])

    @pytest.mark.parametrize("batched", [False, True])
    def test_matches_torch(self, batched: bool) -> None:
        rng = np.random.default_rng(0)
        a = MultiHeadAttention(8, 4, 3, 5, rng)
        h = Tensor(rng.normal(size=(2, 8, 5) if batched else (8, 5)))
        weights = rng.normal(size=h.shape).astype(np.float32)
        out = a.forward(h)
        (out * Tensor(weights)).sum().backward()
        t = {id(p): _torch_param(p) for p in a.parameters()}
        h_t = torch.tensor(h.data.swapaxes(-1, -2), requires_grad=True)
        out_t = _torch_attention(h_t, a, t)
        (out_t * torch.tensor(weights.swapaxes(-1, -2))).sum().backward()
        np.testing.assert_allclose(out.data, out_t.detach().numpy().swapaxes(-1, -2), rtol=1e-4, atol=1e-5)
        assert h_t.grad is not None
        np.testing.assert_allclose(h.grad, h_t.grad.numpy().swapaxes(-1, -2), rtol=1e-4, atol=1e-5)
        _assert_parameter_grads(a.parameters(), t)


def _torch_block(h: torch.Tensor, block: Block, t: dict[int, torch.Tensor]) -> torch.Tensor:
    def ln(z: torch.Tensor, m: LayerNorm) -> torch.Tensor:
        return torch.nn.functional.layer_norm(z, (z.shape[-1],), t[id(m.gamma)], t[id(m.beta)], eps=m.eps)

    # 独立参照もPre-LN順を明示する。バイアスはFFNとLNに残す。
    r = h + _torch_attention(ln(h, block.ln1), block.attn, t)
    hidden = torch.relu(torch.nn.functional.linear(ln(r, block.ln2), t[id(block.ffn1.weight)], t[id(block.ffn1.bias)]))
    return r + torch.nn.functional.linear(hidden, t[id(block.ffn2.weight)], t[id(block.ffn2.bias)])


class TestBlock:
    def test_shapes(self) -> None:
        block = Block(8, 4, 2, 2, 16)
        assert block.ffn1.weight.shape == (16, 8)
        assert block.ffn2.weight.shape == (8, 16)
        assert block.ffn1.bias.shape == (16,)
        assert block.ffn2.bias.shape == (8,)
        assert block.forward(Tensor(np.zeros((8, 5)))).shape == (8, 5)
        assert len(block.parameters()) == 21  # LN(4) + 4ヘッド注意(13) + FFN(4)

    @pytest.mark.parametrize("batched", [False, True])
    def test_matches_torch(self, batched: bool) -> None:
        rng = np.random.default_rng(0)
        block = Block(8, 4, 2, 2, 16, rng)
        _randomize(block.parameters(), rng)
        h = Tensor(rng.normal(size=(2, 8, 5) if batched else (8, 5)))
        weights = rng.normal(size=h.shape).astype(np.float32)
        out = block.forward(h)
        (out * Tensor(weights)).sum().backward()
        t = {id(p): _torch_param(p) for p in block.parameters()}
        h_t = torch.tensor(h.data.swapaxes(-1, -2), requires_grad=True)
        out_t = _torch_block(h_t, block, t)
        (out_t * torch.tensor(weights.swapaxes(-1, -2))).sum().backward()
        np.testing.assert_allclose(out.data, out_t.detach().numpy().swapaxes(-1, -2), rtol=1e-4, atol=1e-5)
        assert h_t.grad is not None
        np.testing.assert_allclose(h.grad, h_t.grad.numpy().swapaxes(-1, -2), rtol=1e-4, atol=1e-5)
        _assert_parameter_grads(block.parameters(), t)


class TestDecoder:
    def _decoder(self, rng: np.random.Generator) -> Decoder:
        return Decoder(7, 5, 8, 4, 2, 2, 16, rng=rng)

    def test_shapes(self) -> None:
        d = self._decoder(np.random.default_rng(0))
        assert len(d.blocks) == 2 and all(len(b.attn.heads) == 4 for b in d.blocks)
        assert d.to_logits.weight.shape == (7, 8)
        assert d.to_logits.bias.shape == (7,)
        assert d.forward(np.array([1, 0, 3, 6, 2])).shape == (7, 5)
        assert len(d.parameters()) == 48  # E/P(2) + block(21)×2 + final LN(2) + output(2)

    def test_does_not_look_at_the_future(self) -> None:
        d = self._decoder(np.random.default_rng(0))
        out = d.forward(np.array([1, 0, 3, 6, 2])).data
        changed = d.forward(np.array([1, 0, 3, 4, 5])).data
        np.testing.assert_allclose(out[:, :3], changed[:, :3], atol=1e-6)
        assert not np.allclose(out[:, 3:], changed[:, 3:])

    def test_future_input_grad_is_zero(self) -> None:
        d = self._decoder(np.random.default_rng(0))
        # 最初の3位置の出力から、後ろ2位置だけで使うE列・P列には勾配が流れない。
        d.forward(np.array([1, 0, 3, 6, 2]))[:, :3].sum().backward()
        np.testing.assert_array_equal(d.embedding.tok_emb.grad[:, [6, 2]], 0)
        np.testing.assert_array_equal(d.embedding.pos_emb.grad[:, 3:], 0)

    @pytest.mark.parametrize("batched", [False, True])
    def test_loss_and_grads_match_torch(self, batched: bool) -> None:
        rng = np.random.default_rng(0)
        d = self._decoder(rng)
        _randomize(d.parameters(), rng)
        ids = np.array([[1, 0, 3, 6, 2], [2, 0, 3, 1, 2]]) if batched else np.array([1, 0, 3, 6, 2])
        targets = np.array([[0, 3, 6, 2, 5], [0, 3, 1, 2, 4]]) if batched else np.array([0, 3, 6, 2, 5])
        logits = d.forward(ids)
        loss = cross_entropy(logits.swapaxes(-1, -2), targets)
        loss.backward()
        t = {id(p): _torch_param(p) for p in d.parameters()}
        e = d.embedding
        h_t = torch.nn.functional.embedding(torch.tensor(ids), t[id(e.tok_emb)].T) + t[id(e.pos_emb)].T
        for block in d.blocks:
            h_t = _torch_block(h_t, block, t)
        ln = d.ln_fin
        g_t = torch.nn.functional.layer_norm(h_t, (8,), t[id(ln.gamma)], t[id(ln.beta)], eps=ln.eps)
        logits_t = torch.nn.functional.linear(g_t, t[id(d.to_logits.weight)], t[id(d.to_logits.bias)])
        loss_t = torch.nn.functional.cross_entropy(logits_t.reshape(-1, 7), torch.tensor(targets).reshape(-1))
        loss_t.backward()
        np.testing.assert_allclose(logits.data, logits_t.detach().numpy().swapaxes(-1, -2), rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(loss.data, loss_t.item(), rtol=1e-5)
        _assert_parameter_grads(d.parameters(), t)

    def test_batched_values_and_mean_grad_equal_individual_sentences(self) -> None:
        d = self._decoder(np.random.default_rng(0))
        ids = np.array([[1, 0, 3, 6, 2], [2, 0, 3, 1, 2]])
        y = np.array([[0, 3, 6, 2, 5], [0, 3, 1, 2, 4]])
        logits = d.forward(ids)
        batch_loss = cross_entropy(logits.swapaxes(-1, -2), y)
        batch_loss.backward()
        grads = [p.grad.copy() for p in d.parameters()]
        d.zero_grad()
        individual_loss = 0.0
        for i in range(2):
            one = d.forward(ids[i])
            np.testing.assert_allclose(logits.data[i], one.data, rtol=1e-5, atol=1e-5)
            loss = cross_entropy(one.T, y[i])
            individual_loss += float(loss.data) / 2
            (loss / 2).backward()  # 全文平均の倍率1/Mを逆伝播にも適用する。
        np.testing.assert_allclose(batch_loss.data, individual_loss, rtol=1e-5)
        for p, expected in zip(d.parameters(), grads, strict=True):
            np.testing.assert_allclose(p.grad, expected, rtol=1e-4, atol=1e-5)
