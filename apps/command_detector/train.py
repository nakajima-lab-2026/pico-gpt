from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
from detector import CommandDetector, Config, command_probability
from tokenizer import Tokenizer

from pico_gpt.functional import cross_entropy

DATA_DIR = Path(__file__).resolve().parent / "data"


def load_examples(path: Path, tokenizer: Tokenizer) -> tuple[np.ndarray, np.ndarray]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    input_ids = np.stack([tokenizer.encode(r["text"]) for r in rows])
    labels = np.array([r["is_command"] for r in rows], dtype=int)
    return input_ids, labels


def train_step(model: CommandDetector, input_ids: np.ndarray, labels: np.ndarray, learning_rate: float) -> float:
    logits = model.forward(input_ids)
    loss = cross_entropy(logits, labels)
    model.zero_grad()
    loss.backward()
    for p in model.parameters():
        p.data -= learning_rate * p.grad
    return float(loss.data)


def main() -> None:
    d_model = 16
    n_heads = 2
    config = Config(
        seq_len=128,
        d_model=d_model,
        n_heads=n_heads,
        d_k=d_model // n_heads,
        d_v=d_model // n_heads,
        d_ff=4 * d_model,
        n_layers=2,
    )
    rng = np.random.default_rng(0)
    model = CommandDetector(config, rng=rng)

    train_ids, train_labels = load_examples(DATA_DIR / "train.jsonl", model.tokenizer)
    test_ids, test_labels = load_examples(DATA_DIR / "test.jsonl", model.tokenizer)
    print(f"vocab_size={model.tokenizer.vocab_size} train={train_ids.shape} test={test_ids.shape}")

    n_numbers = sum(p.data.size for p in model.parameters())
    print(f"parameters={n_numbers} ({n_numbers * 4 / 1024:.2f} KB)")

    n_epochs = 2
    batch_size = 128
    learning_rate = 0.01
    log_every = 100
    for epoch in range(n_epochs):
        order = rng.permutation(len(train_ids))
        losses: list[float] = []
        for step, start in enumerate(range(0, len(order), batch_size)):
            batch = order[start : start + batch_size]
            losses.append(train_step(model, train_ids[batch], train_labels[batch], learning_rate))
            if step % log_every == 0:
                print(f"epoch={epoch} step={step:4d} mean_nll={np.mean(losses[-log_every:]):.4f}")
        predictions = command_probability(model, test_ids, batch_size) > 0.5
        print(f"epoch={epoch} test_accuracy={np.mean(predictions == test_labels):.3f}")

    path = DATA_DIR / f"weights_{datetime.now().astimezone():%Y%m%d-%H%M%S}.npz"
    model.save(path)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
