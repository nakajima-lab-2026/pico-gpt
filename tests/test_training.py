from __future__ import annotations

import hashlib
import json

import numpy as np

from lib.functional import cross_entropy
from lib.model import Decoder
from lib.tensor import Tensor
from main import DATA_DIR, load_training_data, train_step


def test_existing_data_and_single_shift() -> None:
    tokenizer, sentences, inputs, targets = load_training_data()
    assert tokenizer.vocab_size == 153
    assert sentences.shape == (1000, 7)
    assert inputs.shape == targets.shape == (1000, 6)
    assert np.issubdtype(sentences.dtype, np.integer)
    assert sentences.min() >= 0 and sentences.max() < 153
    vocab = json.loads((DATA_DIR / "school_vocab_v1.json").read_text())
    assert not set(vocab["special_tokens"]) & set(tokenizer.words)
    assert not set(vocab["punctuation"]) & set(tokenizer.words)
    for row in sentences:
        np.testing.assert_array_equal(tokenizer.encode(tokenizer.decode(row)), row)
    np.testing.assert_array_equal(inputs, sentences[:, :6])
    np.testing.assert_array_equal(targets, sentences[:, 1:])
    assert inputs[0].tolist() == [53, 123, 0, 45, 99, 82]
    assert targets[0].tolist() == [123, 0, 45, 99, 82, 134]
    # 既存ファイルそのものを使う。Tokenizerの再生成・データ変更を検出する。
    assert hashlib.sha256((DATA_DIR / "school_sentences_v1.jsonl").read_bytes()).hexdigest() == (
        "1b446dde1293c2f1a967e28d4dac6efe1f791e409241c662674b8389c6893ac7"
    )
    assert hashlib.sha256((DATA_DIR / "school_vocab_v1.json").read_bytes()).hexdigest() == (
        "1149ecb71f102f35311a6b4a00226906c1acc963c7455b7977065207a51d45e5"
    )


def test_mean_nll_value_and_gradient_by_hand() -> None:
    # M=2,T=2,K=3。各位置の確率は正規化済みで、正解確率を手で選べる。
    probs = np.array([[[0.2, 0.3, 0.5], [0.1, 0.6, 0.3]], [[0.7, 0.2, 0.1], [0.25, 0.25, 0.5]]])
    y = np.array([[2, 1], [0, 2]])
    logits = Tensor(np.log(probs))
    loss = cross_entropy(logits, y)
    loss.backward()
    expected_loss = -np.log([0.5, 0.6, 0.7, 0.5]).sum() / 4
    expected_grad = (probs - np.eye(3)[y]) / 4  # (p-one_hot(y))/(M·T)
    np.testing.assert_allclose(loss.data, expected_loss, rtol=1e-6)
    np.testing.assert_allclose(logits.grad, expected_grad, atol=1e-7)
    np.testing.assert_allclose(logits.grad.sum(axis=-1), 0, atol=1e-7)


def test_all_1000_sentences_train_and_zero_previous_grads() -> None:
    tokenizer, _, x, y = load_training_data()
    # 本番と同じ2ブロック・各4ヘッド。小さい次元で全データの接続を検証する。
    d = Decoder(tokenizer.vocab_size, 6, 8, 4, 2, 2, 16, rng=np.random.default_rng(0))
    before = [p.data.copy() for p in d.parameters()]
    for p in d.parameters():
        p.grad.fill(123.0)  # 前回の勾配が残ってもtrain_stepでリセットされる。
    value = train_step(d, x, y, 0.1)
    assert np.isfinite(value)
    assert d.forward(x).shape == (1000, 153, 6)
    assert all(np.isfinite(p.grad).all() and np.isfinite(p.data).all() for p in d.parameters())
    assert all(np.any(p.grad != 0) for p in d.parameters())
    assert any(not np.array_equal(old, p.data) for old, p in zip(before, d.parameters(), strict=True))
    for old, p in zip(before, d.parameters(), strict=True):
        np.testing.assert_allclose(p.data, old - 0.1 * p.grad, atol=1e-7)
    assert np.isfinite(train_step(d, x, y, 0.1))
