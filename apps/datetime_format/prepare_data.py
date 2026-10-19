from __future__ import annotations

import json
import random
from collections import Counter
from collections.abc import Callable
from datetime import date, timedelta
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"
MONTHS = [
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
]
WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
FORMATS = [
    "{month} {day}, {year}",
    "{mon} {day}, {year}",
    "{day} {month} {year}",
    "{day} {mon} {year}",
    "{month} {dayth}, {year}",
    "the {dayth} of {month}, {year}",
    "{weekday}, {month} {day}, {year}",
    "{wkd}, {day} {mon} {year}",
    "{m}/{day}/{year}",
    "{year}{mm}{dd}",
]
TRAIN_YEARS = (1950, 2029)
UNSEEN_YEARS = (2030, 2099)
N_TRAIN = 50_000
N_EVAL = 1_000


def ordinal(n: int) -> str:
    suffix = "th" if 11 <= n % 100 <= 13 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def render(fmt: str, d: date) -> str:
    month = MONTHS[d.month - 1]
    weekday = WEEKDAYS[d.weekday()]
    return fmt.format(
        month=month,
        mon=month[:3],
        day=d.day,
        dayth=ordinal(d.day),
        weekday=weekday,
        wkd=weekday[:3],
        m=d.month,
        mm=f"{d.month:02}",
        dd=f"{d.day:02}",
        year=d.year,
    )


def is_held_out(format_index: int, month: int) -> bool:
    """書式ごとに1つの月を学習から外し、書式と月を別々に学べているか（組み合わせの汎化）をtestで確かめる"""
    return month == format_index % 12 + 1


def sample(
    n: int,
    years: tuple[int, int],
    group: str,
    accept: Callable[[int, int], bool],
    exclude: set[str],
    rng: random.Random,
) -> list[dict[str, str | int]]:
    first, last = date(years[0], 1, 1), date(years[1], 12, 31)
    examples: dict[str, dict[str, str | int]] = {}
    while len(examples) < n:
        d = first + timedelta(days=rng.randrange((last - first).days + 1))
        format_index = rng.randrange(len(FORMATS))
        text = render(FORMATS[format_index], d)
        if accept(format_index, d.month) and text not in exclude:
            examples[text] = {"text": text, "date": d.isoformat(), "format": format_index, "group": group}
    return list(examples.values())


def write_jsonl(path: Path, examples: list[dict[str, str | int]]) -> None:
    path.write_text("".join(json.dumps(e) + "\n" for e in examples), encoding="utf-8")
    print(f"{path.name}: {len(examples)} {dict(Counter(e['group'] for e in examples))}")


def main() -> None:
    rng = random.Random(0)

    def seen(format_index: int, month: int) -> bool:
        return not is_held_out(format_index, month)

    train = sample(N_TRAIN, TRAIN_YEARS, "train", seen, set(), rng)
    used = {str(e["text"]) for e in train}
    val = sample(N_EVAL, TRAIN_YEARS, "iid", seen, used, rng)
    used |= {str(e["text"]) for e in val}
    test = sample(N_EVAL, TRAIN_YEARS, "iid", seen, used, rng)
    test += sample(N_EVAL, UNSEEN_YEARS, "unseen_year", seen, used, rng)
    test += sample(N_EVAL, TRAIN_YEARS, "unseen_combo", is_held_out, used, rng)

    DATA_DIR.mkdir(exist_ok=True)
    write_jsonl(DATA_DIR / "train.jsonl", train)
    write_jsonl(DATA_DIR / "val.jsonl", val)
    write_jsonl(DATA_DIR / "test.jsonl", test)


if __name__ == "__main__":
    main()
