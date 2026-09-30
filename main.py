from __future__ import annotations

from pathlib import Path

import numpy as np

from lib.functional import cross_entropy
from lib.model import Decoder


def main() -> None:
    # 仮データ: README.md を文字単位で切る。長谷川くんのデータが来たら差し替える
    # TODO(竹内): data/ の単語データ（lib/tokenizer.py の Tokenizer, load_sentences）に差し替える。
    #   1 単語 = 1 トークン・句読点なしで 1 文 = 7 単語 (N = 7) なので、seq_len = 6、vocab_size = 153 になる
    text = Path("README.md").read_text(encoding="utf-8")
    chars = sorted(set(text))
    vocab_size = len(chars)  # ノートの K
    stoi = {c: i for i, c in enumerate(chars)}

    seq_len = 15  # ノートの N-1
    sentence = text[: seq_len + 1]  # ノートの s = (w_1, ..., w_N)
    input_ids = np.array([stoi[c] for c in sentence[:-1]])  # ノートの入力列 u = (w_1, ..., w_{N-1})
    targets = np.array([stoi[c] for c in sentence[1:]])  # ノートの目標列 y = (w_2, ..., w_N)

    # 大きさ。H・d_k・d_v・d_ff は原論文の慣例 (d_k = d_v = d / H、d_ff = 4d) に合わせた仮の値
    d_model = 32  # ノートの d
    n_heads = 4  # ノートの H
    d_k = d_v = d_model // n_heads
    d_ff = 4 * d_model

    rng = np.random.default_rng(0)
    model = Decoder(vocab_size, seq_len, d_model, n_heads, d_k, d_v, d_ff, rng=rng)

    print(f"K (vocab_size)     = {vocab_size}")
    print(f"sentence           = {sentence!r}")
    print(f"input_ids          = {input_ids.tolist()}  shape={input_ids.shape}")
    print(f"targets            = {targets.tolist()}  shape={targets.shape}")

    # 部品を 1 つずつ通して形を見る（ノートの図 tex:286-296 の順）
    block = model.blocks[0]
    x = model.embedding.forward(input_ids)  # 埋め込み x (tex:350)
    h_tilde = block.ln1.forward(x)  # LN^(1,1) (tex:386-394)
    a = block.attn.forward(h_tilde)  # 因果的多頭自己注意 (tex:397-463)
    h1 = block.forward(x)  # ブロック 1 の出力 h^(1) (tex:498)
    logits = model.forward(input_ids)  # ロジット (tex:511-512)
    print(f"x                  shape={x.shape}")
    print(f"LN(x)              shape={h_tilde.shape}")
    print(f"attention a        shape={a.shape}")
    print(f"block 1 output     shape={h1.shape}")
    print(f"logits             shape={logits.shape}")
    n_numbers = sum(p.data.size for p in model.parameters())
    print(f"parameters         {len(model.parameters())} tensors, {n_numbers} numbers")

    # 動作確認: 同じ 1 文で数回更新して、損失が下がるか見る（学習の回し方はセミナーで決める）
    # TODO(竹内): 今は 1 文だけで学習している。1000 文（ノートの M）の回し方を決めて書き換える
    print(f"\nlog K              = {np.log(vocab_size):.4f}  (expected loss before training)")
    learning_rate = 0.1
    for step in range(51):
        loss = cross_entropy(model.forward(input_ids), targets)  # 平均（ノートの和 ÷ T）
        model.zero_grad()
        loss.backward()
        for p in model.parameters():  # SGD (linear_fitting.py と同じ)
            p.data -= learning_rate * p.grad
        if step % 10 == 0:
            print(f"step={step:3d} loss={float(loss.data):.4f}")


if __name__ == "__main__":
    main()
