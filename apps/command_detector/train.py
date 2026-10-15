from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from detector import CommandDetector, Config, command_probability
from tokenizer import Tokenizer

from pico_gpt.functional import cross_entropy

DATA_DIR = Path(__file__).resolve().parent / "data"
N_VAL = 5000
# パラメータ数を約10kに揃えるため、Attentionの有無などに応じてd_ffを変える
CONFIGS = {
    "transformer": Config("transformer", seq_len=128, d_model=16, d_ff=64, n_layers=2, n_heads=2),
    "no_attention": Config("no_attention", seq_len=128, d_model=16, d_ff=96, n_layers=2),
    "bag": Config("bag", seq_len=128, d_model=16, d_ff=128, n_layers=2),
}


def load_examples(path: Path, tokenizer: Tokenizer) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    input_ids = np.stack([tokenizer.encode(r["text"]) for r in rows])
    labels = np.array([r["is_command"] for r in rows], dtype=int)
    groups = np.array(["command" if r["is_command"] else r["source"] for r in rows])
    return input_ids, labels, groups


def accuracy(model: CommandDetector, input_ids: np.ndarray, labels: np.ndarray, groups: np.ndarray) -> str:
    correct = (command_probability(model, input_ids) > 0.5) == labels
    by_group = " ".join(f"{g}={correct[groups == g].mean():.3f}" for g in sorted(set(groups)))
    return f"{correct.mean():.3f} ({by_group})"


def train_step(model: CommandDetector, input_ids: np.ndarray, labels: np.ndarray, learning_rate: float) -> float:
    logits = model.forward(input_ids)
    loss = cross_entropy(logits, labels)
    model.zero_grad()
    loss.backward()
    for p in model.parameters():
        p.data -= learning_rate * p.grad
    return float(loss.data)


def main() -> None:
    parser = argparse.ArgumentParser(description="コマンド判定モデルを学習し、重みをdata/に保存する")
    parser.add_argument("architecture", choices=list(CONFIGS))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    model = CommandDetector(CONFIGS[args.architecture], rng=rng)

    # train.jsonlはシャッフル済みなので先頭をvalにする
    ids, labels, groups = load_examples(DATA_DIR / "train.jsonl", model.tokenizer)
    val = ids[:N_VAL], labels[:N_VAL], groups[:N_VAL]
    train_ids, train_labels = ids[N_VAL:], labels[N_VAL:]
    test = load_examples(DATA_DIR / "test.jsonl", model.tokenizer)
    print(f"vocab_size={model.tokenizer.vocab_size} train={train_ids.shape} val={val[0].shape} test={test[0].shape}")

    n_numbers = sum(p.data.size for p in model.parameters())
    print(f"{model.config}\nparameters={n_numbers} ({n_numbers * 4 / 1024:.2f} KB)")

    n_epochs = 2
    batch_size = 128
    learning_rate = 0.01
    log_every = 100
    for epoch in range(n_epochs):
        start_time = time.perf_counter()
        order = rng.permutation(len(train_ids))
        losses: list[float] = []
        for step, start in enumerate(range(0, len(order), batch_size)):
            batch = order[start : start + batch_size]
            losses.append(train_step(model, train_ids[batch], train_labels[batch], learning_rate))
            if step % log_every == 0:
                print(f"epoch={epoch} step={step:4d} mean_nll={np.mean(losses[-log_every:]):.4f}")
        elapsed = time.perf_counter() - start_time
        print(f"epoch={epoch} time={elapsed:.0f}s val_accuracy={accuracy(model, *val)}")
    print(f"test_accuracy={accuracy(model, *test)}")

    path = DATA_DIR / f"weights_{datetime.now().astimezone():%Y%m%d-%H%M%S}_{args.architecture}.npz"
    model.save(path)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
