from __future__ import annotations

import json
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path

import numpy as np
from decoder import Config, SchoolDecoder
from tokenizer import Tokenizer

from pico_gpt.functional import cross_entropy
from pico_gpt.tensor import Tensor

DATA_DIR = Path(__file__).resolve().parent / "data"


def load_vocab(path: Path) -> list[str]:
    return json.loads(path.read_text(encoding="utf-8"))["vocab"]


def load_sentences(path: Path, tokenizer: Tokenizer) -> np.ndarray:
    lines = path.read_text(encoding="utf-8").splitlines()
    return np.stack([tokenizer.encode(json.loads(line)["text"]) for line in lines if line])


def split(sentences: np.ndarray, n_val: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    order = rng.permutation(len(sentences))
    return sentences[order[n_val:]], sentences[order[:n_val]]


def iterate_minibatches(sentences: np.ndarray, batch_size: int, rng: np.random.Generator) -> Iterator[np.ndarray]:
    shuffled = rng.permutation(sentences)
    for start in range(0, len(shuffled), batch_size):
        yield shuffled[start : start + batch_size]


def next_token_loss(model: SchoolDecoder, sentences: np.ndarray) -> Tensor:
    logits = model.forward(sentences[:, :-1])
    return cross_entropy(logits, sentences[:, 1:])


def evaluate(model: SchoolDecoder, sentences: np.ndarray) -> float:
    return float(next_token_loss(model, sentences).data)


def train_step(model: SchoolDecoder, sentences: np.ndarray, learning_rate: float) -> None:
    loss = next_token_loss(model, sentences)
    model.zero_grad()
    loss.backward()
    for p in model.parameters():
        p.data -= learning_rate * p.grad


def main() -> None:
    words = load_vocab(DATA_DIR / "school_vocab_v1.json")
    sentences = load_sentences(DATA_DIR / "school_sentences_v1.jsonl", Tokenizer(words))
    rng = np.random.default_rng(0)
    train_sentences, val_sentences = split(sentences, len(sentences) // 10, rng)
    print(f"vocab_size={len(words)} train={train_sentences.shape} val={val_sentences.shape}")
    print(f"log(vocab_size)={np.log(len(words)):.4f} (uniform prediction reference)")

    d_model = 16
    n_heads = 2
    config = Config(
        words=words,
        seq_len=sentences.shape[-1] - 1,
        d_model=d_model,
        n_heads=n_heads,
        d_k=d_model // n_heads,
        d_v=d_model // n_heads,
        d_ff=2 * d_model,
        n_layers=2,
    )
    model = SchoolDecoder(config, rng=rng)
    n_numbers = sum(p.data.size for p in model.parameters())
    print(f"parameters={n_numbers} ({n_numbers * 4 / 1024:.2f} KB)")

    n_epochs = 100
    batch_size = 100
    learning_rate = 0.1
    log_every = 5
    step = 0
    for epoch in range(1, n_epochs + 1):
        for batch in iterate_minibatches(train_sentences, batch_size, rng):
            train_step(model, batch, learning_rate)
            step += 1
        if epoch % log_every == 0:
            train_loss = evaluate(model, train_sentences)
            val_loss = evaluate(model, val_sentences)
            print(f"epoch={epoch:3d} step={step:4d} train_nll={train_loss:.4f} val_nll={val_loss:.4f}")

    path = DATA_DIR / f"weights_{datetime.now().astimezone():%Y%m%d-%H%M%S}.npz"
    model.save(path)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
