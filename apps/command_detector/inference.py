from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from detector import CommandDetector, command_probability

DATA_DIR = Path(__file__).resolve().parent / "data"


def latest_weights() -> Path:
    paths = sorted(DATA_DIR.glob("weights_*.npz"))
    if not paths:
        raise SystemExit(f"{DATA_DIR} に重みがありません。先に学習してください")
    return paths[-1]


def main() -> None:
    parser = argparse.ArgumentParser(description="テキストがLinuxコマンドかどうかを判定する")
    parser.add_argument("texts", nargs="+", help="判定するテキスト")
    parser.add_argument("--weights", type=Path, help="重みファイル。省略時はdata/内の最新")
    args = parser.parse_args()

    weights: Path = args.weights or latest_weights()
    print(f"weights: {weights.name}")
    model = CommandDetector.load(weights)
    input_ids = np.stack([model.tokenizer.encode(t) for t in args.texts])
    for text, p in zip(args.texts, command_probability(model, input_ids), strict=True):
        print(f"{'command' if p > 0.5 else 'english':>7} (P(command)={p:.3f}): {text}")


if __name__ == "__main__":
    main()
