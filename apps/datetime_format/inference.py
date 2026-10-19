from __future__ import annotations

import argparse
from pathlib import Path

from converter import DateConverter

DATA_DIR = Path(__file__).resolve().parent / "data"


def latest_weights() -> Path:
    paths = sorted(DATA_DIR.glob("weights_*.npz"))
    if not paths:
        raise SystemExit(f"{DATA_DIR} に重みがありません。先に学習してください")
    return paths[-1]


def main() -> None:
    parser = argparse.ArgumentParser(description="英語の日付表記をYYYY-MM-DDに変換する")
    parser.add_argument("texts", nargs="+", help="変換するテキスト（例: 'march 5, 2021'）")
    parser.add_argument("--weights", type=Path, help="重みファイル。省略時はdata/内の最新")
    args = parser.parse_args()

    weights: Path = args.weights or latest_weights()
    print(f"weights: {weights.name}")
    model = DateConverter.load(weights)
    for text, output in zip(args.texts, model.convert(args.texts), strict=True):
        print(f"{output}  <- {text}")


if __name__ == "__main__":
    main()
