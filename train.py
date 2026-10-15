from __future__ import annotations

from pathlib import Path

import numpy as np

from lib.functional import cross_entropy
from lib.model import Decoder
from lib.tokenizer import Tokenizer, load_sentences

DATA_DIR = Path(__file__).resolve().parent / "data"
CHECKPOINT_PATH = Path(__file__).resolve().parent / "checkpoints" / "model.npz"


def load_training_data() -> tuple[Tokenizer, np.ndarray, np.ndarray, np.ndarray]:
    tokenizer = Tokenizer.from_vocab_file(DATA_DIR / "school_vocab_v1.json")
    sentences = load_sentences(DATA_DIR / "school_sentences_v1.jsonl", tokenizer)
    inputs = sentences[:, :-1]
    targets = sentences[:, 1:]
    return tokenizer, sentences, inputs, targets


def build_model(vocab_size: int, seq_len: int, rng: np.random.Generator | None = None) -> Decoder:
    d_model = 32
    n_heads = 4
    d_k = d_v = d_model // n_heads
    d_ff = 4 * d_model
    return Decoder(vocab_size, seq_len, d_model, n_heads, d_k, d_v, d_ff, rng=rng)


def train_step(model: Decoder, input_ids: np.ndarray, targets: np.ndarray, learning_rate: float) -> float:
    logits = model.forward(input_ids)
    loss = cross_entropy(logits, targets)
    model.zero_grad()
    loss.backward()
    for p in model.parameters():
        p.data -= learning_rate * p.grad
    return float(loss.data)


def main() -> None:
    tokenizer, sentences, input_ids, targets = load_training_data()
    vocab_size = tokenizer.vocab_size
    seq_len = input_ids.shape[-1]

    model = build_model(vocab_size, seq_len, rng=np.random.default_rng(0))

    print(f"K (vocab_size)     = {vocab_size}")
    print(f"sentences          shape={sentences.shape}")
    print(f"first sentence     = {tokenizer.decode(sentences[0])!r}")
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
    for step in range(501):
        loss = train_step(model, input_ids, targets, learning_rate)
        if step % 10 == 0:
            print(f"step={step:3d} mean_nll={loss:.4f}")

    CHECKPOINT_PATH.parent.mkdir(exist_ok=True)
    np.savez(CHECKPOINT_PATH, *[p.data for p in model.parameters()])
    print(f"\nsaved {CHECKPOINT_PATH}")


if __name__ == "__main__":
    main()
