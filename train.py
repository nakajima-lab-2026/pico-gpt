from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np

from lib.functional import cross_entropy
from lib.model import Decoder
from lib.tensor import Tensor
from lib.tokenizer import Tokenizer, load_sentences

DATA_DIR = Path(__file__).resolve().parent / "data"
CHECKPOINT_PATH = Path(__file__).resolve().parent / "checkpoints" / "model.npz"
VAL_RATIO = 0.1


def load_dataset() -> tuple[Tokenizer, np.ndarray]:
    tokenizer = Tokenizer.from_vocab_file(DATA_DIR / "school_vocab_v1.json")
    sentences = load_sentences(DATA_DIR / "school_sentences_v1.jsonl", tokenizer)
    return tokenizer, sentences


def split_train_val(sentences: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    shuffled = rng.permutation(sentences)
    n_val = int(len(sentences) * VAL_RATIO)
    return shuffled[n_val:], shuffled[:n_val]


def iterate_minibatches(sentences: np.ndarray, batch_size: int, rng: np.random.Generator) -> Iterator[np.ndarray]:
    shuffled = rng.permutation(sentences)
    for start in range(0, len(shuffled), batch_size):
        yield shuffled[start : start + batch_size]


def build_model(vocab_size: int, seq_len: int, rng: np.random.Generator | None = None) -> Decoder:
    d_model = 32
    n_heads = 4
    d_k = d_v = d_model // n_heads
    d_ff = 4 * d_model
    return Decoder(vocab_size, seq_len, d_model, n_heads, d_k, d_v, d_ff, rng=rng)


def mean_nll(model: Decoder, sentences: np.ndarray) -> Tensor:
    logits = model.forward(sentences[:, :-1])
    return cross_entropy(logits, sentences[:, 1:])


def train_step(model: Decoder, sentences: np.ndarray, learning_rate: float) -> None:
    loss = mean_nll(model, sentences)
    model.zero_grad()
    loss.backward()
    for p in model.parameters():
        p.data -= learning_rate * p.grad


def main() -> None:
    tokenizer, sentences = load_dataset()
    rng = np.random.default_rng(0)
    train_sentences, val_sentences = split_train_val(sentences, rng)
    input_ids = train_sentences[:, :-1]
    targets = train_sentences[:, 1:]
    vocab_size = tokenizer.vocab_size
    seq_len = input_ids.shape[-1]

    model = build_model(vocab_size, seq_len, rng=np.random.default_rng(0))

    print(f"K (vocab_size)     = {vocab_size}")
    print(f"train sentences    shape={train_sentences.shape}")
    print(f"val sentences      shape={val_sentences.shape}")
    print(f"first sentence     = {tokenizer.decode(train_sentences[0])!r}")
    print(f"input_ids[0]       = {input_ids[0].tolist()}  batch shape={input_ids.shape}")
    print(f"targets[0]         = {targets[0].tolist()}  batch shape={targets.shape}")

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

    print(f"\nlog K              = {np.log(vocab_size):.4f}  (uniform prediction reference)")
    learning_rate = 0.1
    batch_size = 100
    n_epochs = 100
    step = 0
    for epoch in range(1, n_epochs + 1):
        for batch in iterate_minibatches(train_sentences, batch_size, rng):
            train_step(model, batch, learning_rate)
            step += 1
        if epoch % 5 == 0:
            train_nll = float(mean_nll(model, train_sentences).data)
            val_nll = float(mean_nll(model, val_sentences).data)
            print(f"epoch={epoch:3d} step={step:4d} train_nll={train_nll:.4f} val_nll={val_nll:.4f}")

    CHECKPOINT_PATH.parent.mkdir(exist_ok=True)
    np.savez(CHECKPOINT_PATH, *[p.data for p in model.parameters()])
    print(f"\nsaved {CHECKPOINT_PATH}")


if __name__ == "__main__":
    main()
