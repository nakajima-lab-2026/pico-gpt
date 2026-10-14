from __future__ import annotations

import json
import random
import string
from collections import Counter, defaultdict
from collections.abc import Iterable
from itertools import zip_longest
from pathlib import Path

from datasets import Dataset, load_dataset

DATA_DIR = Path(__file__).resolve().parent / "data"
ALFA = "westenfelder/NL2SH-ALFA"
ALFA_REVISION = "a99cb5784cf5c2a42b1cc26c1903d9c3b35206ba"
TATOEBA = "mteb/tatoeba-bitext-mining"
TATOEBA_REVISION = "4f65d2990c55534b6aa84eeb7da78b1f13c97426"
NQ = "sentence-transformers/natural-questions"
NQ_REVISION = "f9e894e1081e206e577b4eaa9ee6de2b06ae6f17"

N_TEST_SENTENCES = 2000
MAX_SPAN_WORDS = 3
LENGTH_BIN = 8


def load_rows(repo: str, revision: str, config: str | None, split: str) -> Dataset:
    rows = load_dataset(repo, config, split=split, revision=revision)
    assert isinstance(rows, Dataset)
    return rows


def clean(texts: Iterable[str]) -> set[str]:
    stripped = (t.strip() for t in texts)
    return {t for t in stripped if t and t.isascii() and t.isprintable()}


def split_off(texts: set[str], n: int, rng: random.Random) -> tuple[set[str], set[str]]:
    shuffled = sorted(texts)
    rng.shuffle(shuffled)
    return set(shuffled[n:]), set(shuffled[:n])


def spans(sentences: set[str], rng: random.Random) -> set[str]:
    """各文から1〜MAX_SPAN_WORDS語の連続した断片を1つずつ切り出す"""
    result: set[str] = set()
    for sentence in sorted(sentences):
        words = [w for w in (w.strip(string.punctuation) for w in sentence.split()) if w]
        if words:
            n = rng.randint(1, min(MAX_SPAN_WORDS, len(words)))
            start = rng.randrange(len(words) - n + 1)
            result.add(" ".join(words[start : start + n]))
    return result


def english_pool(alfa: set[str], tatoeba: set[str], nq: set[str], rng: random.Random) -> dict[str, str]:
    sources = {"alfa": alfa, "tatoeba": tatoeba, "nq": nq, "span": spans(tatoeba | nq, rng)}
    pool: dict[str, str] = {}
    for source, texts in sources.items():
        for t in sorted(texts):
            pool.setdefault(t, source)
    return pool


def length_bin(text: str) -> int:
    return len(text) // LENGTH_BIN


def length_matched(english: dict[str, str], commands: set[str], rng: random.Random) -> tuple[list[str], list[str]]:
    """文字数の区間ごとに英文とコマンドを同数ずつ選び、長さが判定の手掛かりにならないようにする。
    英文は区間内でソースが偏らないよう、ソースごとに1件ずつ順番に選ぶ"""
    english_bins: defaultdict[int, defaultdict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for t in sorted(english):
        english_bins[length_bin(t)][english[t]].append(t)
    command_bins: defaultdict[int, list[str]] = defaultdict(list)
    for t in sorted(commands):
        command_bins[length_bin(t)].append(t)

    matched_english: list[str] = []
    matched_commands: list[str] = []
    for length, bin_commands in command_bins.items():
        by_source = [rng.sample(texts, len(texts)) for texts in english_bins[length].values()]
        round_robin = [t for row in zip_longest(*by_source) for t in row if t is not None]
        n = min(len(bin_commands), len(round_robin))
        matched_english += round_robin[:n]
        matched_commands += rng.sample(bin_commands, n)
    return matched_english, matched_commands


def build_split(
    english: dict[str, str], commands: set[str], command_names: set[str], rng: random.Random
) -> list[dict[str, str | bool]]:
    # 両クラスに現れるテキストと、コマンド名そのものである1語（top, date等）はラベルが矛盾するので除く
    ambiguous = english.keys() & commands
    english = {t: s for t, s in english.items() if t not in ambiguous and t.lower() not in command_names}
    matched_english, matched_commands = length_matched(english, commands - ambiguous, rng)

    examples: list[dict[str, str | bool]] = [
        {"text": t, "is_command": False, "source": english[t]} for t in matched_english
    ]
    examples += [{"text": t, "is_command": True, "source": "alfa"} for t in matched_commands]
    rng.shuffle(examples)
    return examples


def write_jsonl(path: Path, examples: list[dict[str, str | bool]]) -> None:
    path.write_text("".join(json.dumps(e) + "\n" for e in examples), encoding="utf-8")
    counts = Counter(("command" if e["is_command"] else "english", e["source"]) for e in examples)
    print(f"{path.name}: {len(examples)} {dict(sorted(counts.items()))}")


def main() -> None:
    rng = random.Random(0)
    # NL2SH-ALFAはsplitではなくconfigでtrain/testを分けている
    alfa_train = load_rows(ALFA, ALFA_REVISION, "train", "train")
    alfa_test = load_rows(ALFA, ALFA_REVISION, "test", "train")
    tatoeba_train, tatoeba_test = split_off(
        clean(load_rows(TATOEBA, TATOEBA_REVISION, "default", "test")["sentence2"]), N_TEST_SENTENCES, rng
    )
    nq_train, nq_test = split_off(clean(load_rows(NQ, NQ_REVISION, None, "train")["query"]), N_TEST_SENTENCES, rng)

    commands_train = clean(alfa_train["bash"])
    commands_test = clean(alfa_test["bash"])
    command_names = {c.split()[0].lower() for c in commands_train | commands_test}

    test = build_split(
        english_pool(clean(alfa_test["nl"]), tatoeba_test, nq_test, rng), commands_test, command_names, rng
    )
    test_texts = {str(e["text"]) for e in test}
    train_english = english_pool(clean(alfa_train["nl"]), tatoeba_train, nq_train, rng)
    train = build_split(
        {t: s for t, s in train_english.items() if t not in test_texts},
        commands_train - test_texts,
        command_names,
        rng,
    )

    DATA_DIR.mkdir(exist_ok=True)
    write_jsonl(DATA_DIR / "train.jsonl", train)
    write_jsonl(DATA_DIR / "test.jsonl", test)


if __name__ == "__main__":
    main()
