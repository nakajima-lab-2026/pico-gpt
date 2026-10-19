from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from converter import OUTPUT_LEN, Config, DateConverter
from tokenizer import Tokenizer

from pico_gpt.functional import cross_entropy

DATA_DIR = Path(__file__).resolve().parent / "data"
CONFIGS = {
    "attention": Config("attention", src_seq_len=32, d_model=32, n_heads=4, d_ff=64, n_layers=2),
    "bottleneck": Config("bottleneck", src_seq_len=32, d_model=32, n_heads=4, d_ff=64, n_layers=2),
}


def load_rows(path: Path) -> list[dict[str, str]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def to_ids(model: DateConverter, rows: list[dict[str, str]]) -> tuple[np.ndarray, np.ndarray]:
    src_ids = np.stack([model.tokenizer.encode(r["text"], model.config.src_seq_len) for r in rows])
    tgt_ids = np.stack([model.tokenizer.encode(r["date"], OUTPUT_LEN) for r in rows])
    return src_ids, tgt_ids


def exact_match(model: DateConverter, rows: list[dict[str, str]]) -> str:
    predictions = model.convert([r["text"] for r in rows])
    correct = np.array([p == r["date"] for p, r in zip(predictions, rows, strict=True)])
    groups = np.array([r["group"] for r in rows])
    by_group = " ".join(f"{g}={correct[groups == g].mean():.3f}" for g in sorted(set(groups)))
    return f"{correct.mean():.3f} ({by_group})"


def train_step(model: DateConverter, src_ids: np.ndarray, tgt_ids: np.ndarray, learning_rate: float) -> float:
    # teacher forcing: Decoderには正解を1文字右にずらして入力し、各位置で次の文字を予測させる
    decoder_input = np.concatenate([np.full((len(tgt_ids), 1), Tokenizer.BOS_ID), tgt_ids[:, :-1]], axis=1)
    loss = cross_entropy(model.forward(src_ids, decoder_input), tgt_ids)
    model.zero_grad()
    loss.backward()
    for p in model.parameters():
        p.data -= learning_rate * p.grad
    return float(loss.data)


def main() -> None:
    parser = argparse.ArgumentParser(description="日付の書式変換モデルを学習し、重みをdata/に保存する")
    parser.add_argument("architecture", choices=list(CONFIGS))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    model = DateConverter(CONFIGS[args.architecture], rng=rng)
    train_ids, train_targets = to_ids(model, load_rows(DATA_DIR / "train.jsonl"))
    val_rows = load_rows(DATA_DIR / "val.jsonl")
    test_rows = load_rows(DATA_DIR / "test.jsonl")
    print(f"vocab_size={model.tokenizer.vocab_size} train={train_ids.shape} val={len(val_rows)} test={len(test_rows)}")

    n_numbers = sum(p.data.size for p in model.parameters())
    print(f"{model.config}\nparameters={n_numbers} ({n_numbers * 4 / 1024:.2f} KB)")

    n_epochs = 5
    batch_size = 128
    learning_rate = 0.1
    log_every = 100
    for epoch in range(n_epochs):
        start_time = time.perf_counter()
        order = rng.permutation(len(train_ids))
        losses: list[float] = []
        for step, start in enumerate(range(0, len(order), batch_size)):
            batch = order[start : start + batch_size]
            losses.append(train_step(model, train_ids[batch], train_targets[batch], learning_rate))
            if step % log_every == 0:
                print(f"epoch={epoch} step={step:4d} mean_nll={np.mean(losses[-log_every:]):.4f}")
        elapsed = time.perf_counter() - start_time
        print(f"epoch={epoch} time={elapsed:.0f}s val_exact_match={exact_match(model, val_rows)}")
    print(f"test_exact_match={exact_match(model, test_rows)}")

    path = DATA_DIR / f"weights_{datetime.now().astimezone():%Y%m%d-%H%M%S}_{args.architecture}.npz"
    model.save(path)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
