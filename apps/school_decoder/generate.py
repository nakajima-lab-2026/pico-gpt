from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from decoder import SchoolDecoder

from pico_gpt.functional import softmax

DATA_DIR = Path(__file__).resolve().parent / "data"


def latest_weights() -> Path:
    paths = sorted(DATA_DIR.glob("weights_*.npz"))
    if not paths:
        raise SystemExit(f"{DATA_DIR} に重みがありません。先に学習してください")
    return paths[-1]


def sample_top_p(probs: np.ndarray, top_p: float, rng: np.random.Generator) -> int:
    order = np.argsort(probs)[::-1]
    n_keep = np.searchsorted(np.cumsum(probs[order]), top_p) + 1
    nucleus = order[:n_keep]
    return int(rng.choice(nucleus, p=probs[nucleus] / probs[nucleus].sum()))


def generate(
    model: SchoolDecoder, prompt_ids: np.ndarray, length: int, top_p: float, rng: np.random.Generator
) -> np.ndarray:
    cache = model.decoder.new_cache()
    ids = new_ids = prompt_ids
    while len(ids) < length:
        probs = softmax(model.forward(new_ids, cache)[-1]).data
        new_ids = np.array([sample_top_p(probs, top_p, rng)])
        ids = np.append(ids, new_ids)
    return ids


def main() -> None:
    parser = argparse.ArgumentParser(description="文頭の語に続けて文を生成する")
    parser.add_argument("prompts", nargs="+", help="文頭の語（例: i, teacher, my）")
    parser.add_argument("--weights", type=Path, help="重みファイル。省略時はdata/内の最新")
    args = parser.parse_args()

    weights: Path = args.weights or latest_weights()
    print(f"weights: {weights.name}")
    model = SchoolDecoder.load(weights)
    sentence_len = model.config.seq_len + 1
    top_p = 0.9
    rng = np.random.default_rng()
    for prompt in args.prompts:
        ids = generate(model, model.tokenizer.encode(prompt), sentence_len, top_p, rng)
        print(model.tokenizer.decode(ids))


if __name__ == "__main__":
    main()
