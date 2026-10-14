from __future__ import annotations

import json
import random
from collections.abc import Iterable
from pathlib import Path

from datasets import Dataset, load_dataset

DATA_DIR = Path(__file__).resolve().parent / "data"
DATASET = "westenfelder/NL2SH-ALFA"
REVISION = "a99cb5784cf5c2a42b1cc26c1903d9c3b35206ba"


def clean(texts: Iterable[str]) -> set[str]:
    stripped = (t.strip() for t in texts)
    return {t for t in stripped if t and t.isascii() and t.isprintable()}


def load_texts(config: str) -> tuple[set[str], set[str]]:
    # NL2SH-ALFAはsplitではなくconfigでtrain/testを分けている
    rows = load_dataset(DATASET, config, split="train", revision=REVISION)
    assert isinstance(rows, Dataset)
    english = clean(rows["nl"])
    commands = clean(rows["bash"])
    ambiguous = english & commands
    return english - ambiguous, commands - ambiguous


def write_jsonl(path: Path, english: set[str], commands: set[str], rng: random.Random) -> None:
    examples = [{"text": t, "is_command": False} for t in sorted(english)]
    examples += [{"text": t, "is_command": True} for t in sorted(commands)]
    rng.shuffle(examples)
    path.write_text("".join(json.dumps(e) + "\n" for e in examples), encoding="utf-8")
    print(f"{path.name}: english={len(english)} commands={len(commands)}")


def main() -> None:
    test_english, test_commands = load_texts("test")
    train_english, train_commands = load_texts("train")
    test_texts = test_english | test_commands

    DATA_DIR.mkdir(exist_ok=True)
    rng = random.Random(0)
    write_jsonl(DATA_DIR / "train.jsonl", train_english - test_texts, train_commands - test_texts, rng)
    write_jsonl(DATA_DIR / "test.jsonl", test_english, test_commands, rng)


if __name__ == "__main__":
    main()
