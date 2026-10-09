from __future__ import annotations

from pathlib import Path

import numpy as np

from lib.functional import cross_entropy
from lib.model import Decoder
from lib.tokenizer import Tokenizer, load_sentences

DATA_DIR = Path(__file__).resolve().parent / "data"


def load_training_data() -> tuple[Tokenizer, np.ndarray, np.ndarray, np.ndarray]:
    """既存school v1を読む。教材1.1のu,yを元の7 IDから1回だけ作る。"""
    tokenizer = Tokenizer.from_vocab_file(DATA_DIR / "school_vocab_v1.json")
    sentences = load_sentences(DATA_DIR / "school_sentences_v1.jsonl", tokenizer)
    # load_sentencesは句読点を除いた全文のIDを返す。内部ではシフトしない。
    # vocabには153語だけが入る。別メタデータの<bos>/<eos>等を追加しない。
    inputs = sentences[:, :-1]  # u^(m) = (w_1,...,w_6): (1000,6)
    targets = sentences[:, 1:]  # y^(m) = (w_2,...,w_7): (1000,6)
    return tokenizer, sentences, inputs, targets


def train_step(model: Decoder, input_ids: np.ndarray, targets: np.ndarray, learning_rate: float) -> float:
    """複数文の予測 → 全文・全位置の平均NLL → 逆伝播 → 1回のSGD更新。"""
    logits = model.forward(input_ids)  # (M,K,T)。各文・位置の語彙ベクトルは列。
    # cross_entropyのAPIは語彙を最後の軸に取るため、損失の境界でだけ(M,T,K)に転置する。
    # 教材3.1: L = -1/(M·T) Σ_m Σ_i log p(y_i^(m)|w_1^(m),...,w_i^(m))。
    loss = cross_entropy(logits.swapaxes(-1, -2), targets)
    model.zero_grad()  # 前回のパラメータ勾配を消してから今回の平均NLLを微分する。
    loss.backward()
    for p in model.parameters():
        p.data -= learning_rate * p.grad  # SGD: θ ← θ - η ∂L/∂θ。従来の更新方法を維持。
    return float(loss.data)


def main() -> None:
    tokenizer, sentences, input_ids, targets = load_training_data()
    vocab_size = tokenizer.vocab_size  # K = 153
    seq_len = input_ids.shape[-1]  # T = N - 1 = 6。元データのNは7。

    # 既存デモの次元・乱数seed・初期化分布・学習率・更新回数を維持する。
    d_model = 32
    n_heads = 4
    d_k = d_v = d_model // n_heads
    d_ff = 4 * d_model
    rng = np.random.default_rng(0)
    model = Decoder(vocab_size, seq_len, d_model, n_heads, d_k, d_v, d_ff, rng=rng)

    print(f"K (vocab_size)     = {vocab_size}")
    print(f"sentences          shape={sentences.shape}")
    print(f"first sentence     = {tokenizer.decode(sentences[0])!r}")
    print(f"input_ids[0]       = {input_ids[0].tolist()}  batch shape={input_ids.shape}")
    print(f"targets[0]         = {targets[0].tolist()}  batch shape={targets.shape}")

    # 第1文で部品ごとの列shapeを見る。複数文の場合は先頭に文の軸Mが付く。
    block = model.blocks[0]
    x = model.embedding.forward(input_ids[0])
    h_tilde = block.ln1.forward(x)
    head = block.attn.heads[0].forward(h_tilde)
    a = block.attn.forward(h_tilde)
    h1 = block.forward(x)
    logits = model.forward(input_ids[0])
    print(f"embedding x        shape={x.shape}")
    print(f"LN(x)              shape={h_tilde.shape}")
    print(f"one head o         shape={head.shape}")
    print(f"multi-head a       shape={a.shape}")
    print(f"block 1 output     shape={h1.shape}")
    print(f"logits             shape={logits.shape}")
    n_numbers = sum(p.data.size for p in model.parameters())
    print(f"parameters         {len(model.parameters())} tensors, {n_numbers} numbers")

    # 1000文×6位置全てで平均して1更新を行う。51更新は接続の動作確認であり精度目標ではない。
    print(f"\nlog K              = {np.log(vocab_size):.4f}  (uniform prediction reference)")
    learning_rate = 0.1
    for step in range(51):
        loss = train_step(model, input_ids, targets, learning_rate)
        if step % 10 == 0:
            print(f"step={step:3d} mean_nll={loss:.4f}")


if __name__ == "__main__":
    main()
