from __future__ import annotations

import numpy as np

from lib.functional import softmax
from train import CHECKPOINT_PATH, build_model, load_training_data


def main() -> None:
    tokenizer, _, input_ids, _ = load_training_data()
    vocab_size = tokenizer.vocab_size
    seq_len = input_ids.shape[-1]

    model = build_model(vocab_size, seq_len)
    with np.load(CHECKPOINT_PATH) as checkpoint:
        for i, p in enumerate(model.parameters()):
            p.data[...] = checkpoint[f"arr_{i}"]

    rng = np.random.default_rng()
    while True:
        prompt = input("\nstart words (empty to quit)> ").strip().lower()
        if not prompt:
            break
        words = prompt.split()
        unknown = [w for w in words if w not in tokenizer.stoi]
        if unknown:
            print(f"not in vocab: {unknown}")
            continue
        if len(words) > seq_len:
            print(f"use 1 to {seq_len} words")
            continue

        generated_ids = tokenizer.encode(prompt)
        while len(generated_ids) <= seq_len:
            logits = model.forward(generated_ids)
            probabilities = softmax(logits[-1], axis=-1).data.astype(np.float64)
            probabilities /= probabilities.sum()
            next_id = rng.choice(vocab_size, p=probabilities)
            generated_ids = np.append(generated_ids, next_id)
        print(f"sample = {tokenizer.decode(generated_ids)!r}")


if __name__ == "__main__":
    main()
