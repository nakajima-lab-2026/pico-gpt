"""school_1k の 13 テンプレートを文型として書き起こし、1k の 1000 文に新しい 9000 文を足して school_10k を作る。
school_5k は 1k の 1000 文に、10k で足した文のうち 4000 文を加えたもの（1k ⊂ 5k ⊂ 10k）。

1k と同じ 153 語・7 語の文だけを作る。テンプレートの比率は 1k に合わせ、作れる文が足りないテンプレートの分は他へ回す。
実行: uv run prepare_data.py
"""

import itertools
import json
import random
from collections import Counter
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"
BASE_PATH = DATA_DIR / "school_1k.jsonl"
VOCAB_PATH = DATA_DIR / "school_vocab.json"
SIZES = {"5k": 5000, "10k": 10000}
TOTAL = SIZES["10k"]
SEED = 0

FREQ = ["always", "usually", "often", "sometimes"]
SUBJECTS = ["math", "science", "english", "history", "music", "art"]
S1 = ["boy", "girl", "child", "junior", "senior", "student", "i", "he", "she"]
S2 = ["club member", "her friend", "his friend", "my friend", "new student", "our class", "smart student"]
PRON = ["i", "he", "she", "we", "they"]
VP_LOC = [
    *[
        (f"study {s}", loc)
        for s in ["math", "science", "english", "history"]
        for loc in ["in classroom", "in library", "at home"]
    ],
    ("practice music", "at school"),
    ("practice music", "in classroom"),
    ("practice music", "at home"),
    ("practice sport", "at school"),
    ("practice sport", "in gym"),
    ("play game", "in gym"),
    ("play game", "in classroom"),
    ("play game", "at home"),
    ("play sport", "at school"),
    ("play sport", "in gym"),
    ("eat lunch", "in cafeteria"),
    ("eat lunch", "near gym"),
    ("eat lunch", "near library"),
    ("read book", "in library"),
    ("read book", "in classroom"),
    ("read book", "at home"),
    ("use computer", "in classroom"),
    ("use computer", "in library"),
    ("use computer", "at home"),
    ("do homework", "in library"),
    ("do homework", "in classroom"),
    ("do homework", "at home"),
    ("write song", "at home"),
    ("write song", "in classroom"),
]
VP = sorted({vp for vp, _ in VP_LOC})
TIME_ROUTINE = [
    "every day",
    "every morning",
    "every week",
    "during break",
    "before class",
    "after class",
    "after school",
]
TIME_SHORT = ["before class", "during break", "after school", "after lunch", "after class"]
POSSESSIVE = {"i": "my", "he": "his", "she": "her", "we": "our", "they": "their"}
OBJECT = {"i": "me", "he": "him", "she": "her", "we": "us", "they": "them"}


def product(*slots: list[str]) -> list[str]:
    return [" ".join(words) for words in itertools.product(*slots)]


def template_a() -> list[str]:
    hard = [vp for vp in VP if vp.startswith(("study", "practice"))]
    singular = [f"{s} {f} {vp} hard {loc}" for s in S1 for f in FREQ for vp, loc in VP_LOC if vp in hard]
    plural = [f"{s} {f} {vp} together {loc}" for s in ["we", "they"] for f in FREQ for vp, loc in VP_LOC]
    return [t + "." for t in singular + plural]


def template_b() -> list[str]:
    return [
        f"{s} {vp} {loc} {t}."
        for s in S1 + ["we", "they"]
        for vp, loc in VP_LOC
        for t in TIME_ROUTINE
        if not (vp == "eat lunch" and t in ["every morning", "every week", "after school"])
        and (loc, t) != ("at home", "during break")
    ]


def template_c() -> list[str]:
    return [
        f"{s} {f} {vp} {t}."
        for s in S2
        for f in FREQ
        for vp in VP
        for t in TIME_SHORT
        if not (vp == "eat lunch" and t in ["after lunch", "after school"])
    ]


def template_d() -> list[str]:
    return [f"{s} will {vp} {loc} tomorrow." for s in S1 + ["we", "they"] for vp, loc in VP_LOC]


def template_e() -> list[str]:
    return [f"{s} {vp} {loc} {t}." for s in S2 for vp, loc in VP_LOC for t in ["now", "today", "yesterday"]]


def template_f() -> list[str]:
    times = ["every day", "every morning", "every week", "during break", "before class", "after class", "after school"]
    do_not = [
        f"{s} do not {vp} {t}"
        for s in S1 + ["we", "they"]
        for vp in VP
        for t in times
        if not (vp == "eat lunch" and t in ["every morning", "every week", "after school"])
    ]
    can_not = [
        f"{p} can not {vp} {t}"
        for p in PRON
        for vp in VP + ["go home"]
        for t in ["after class", "after school"]
        if (vp, t) != ("eat lunch", "after school")
    ]
    return [t + "." for t in do_not + can_not]


def template_g() -> list[str]:
    sentences = [
        *product(["my teacher", "our teacher"], FREQ, ["ask question"], ["after test", "before class"]),
        *product(["my teacher", "our teacher"], ["teach"], SUBJECTS, ["in classroom"], ["now", "today", "yesterday"]),
        *product(["teacher give"], SUBJECTS, ["lesson after"], ["school", "class"], ["today", "yesterday"]),
        *product(
            ["teacher give"],
            ["book", "homework", "test"],
            ["to"],
            ["me", "him", "us", "them"],
            ["every week", "every day", "before lunch", "after class", "after school", "every morning"],
        ),
        *product(
            ["teacher help"],
            ["me", "him", "us", "them"],
            ["with"],
            ["math", "science", "english", "history", "homework"],
            ["during break", "every day", "after class", "after school", "every morning"],
        ),
        *product(["teacher speak english in class"], ["after lunch", "every day", "every morning"]),
    ]
    return [t + "." for t in sentences]


def template_h() -> list[str]:
    states = [
        "busy before exam",
        "early for school",
        "excited about festival",
        "happy about festival",
        "late for practice",
        "quiet during test",
        "tired after exam",
    ]
    good_at = [
        f"{p} be {adj} at {a} and {b}"
        for p in PRON
        for adj in ["good", "bad"]
        for a, b in itertools.combinations(SUBJECTS, 2)
    ]
    sentences = [
        *product(SUBJECTS, ["class be fun for"], ["me", "us"], ["today", "yesterday"]),
        *product(
            SUBJECTS, ["test", "homework"], ["be"], ["difficult", "easy"], ["for"], ["me", "us"], ["today", "yesterday"]
        ),
        *product(
            ["cafeteria", "gym", "library", "classroom"],
            ["be clean"],
            ["after class", "during lunch", "in morning", "during test"],
            ["every day"],
        ),
        *product(S2, ["be"], states, ["today", "yesterday"]),
        *good_at,
        *product(["my teacher", "our teacher"], ["be kind to every student"]),
        *product(["teacher", "senior"], ["always be kind to new"], ["student", "junior", "member"]),
    ]
    return [t + "." for t in sentences]


def template_i() -> list[str]:
    pairs = ["boy and girl", "parent and child", "senior and junior", "teacher and student"]
    sentences = [
        *[f"{s} be hard, but {p} like it." for s in SUBJECTS for p in PRON],
        *[
            f"{s} be difficult, but {p} study hard."
            for s in ["exam", "math", "science", "history", "english"]
            for p in PRON
        ],
        *[
            f"{pair} {vp} together today."
            for pair in pairs
            for vp in ["clean classroom", "eat lunch", "play game", "read book"]
        ],
        *[f"{p} be excited because festival be tomorrow." for p in PRON],
        *[
            f"{p} be happy because {r}."
            for p in PRON
            for r in ["test be easy", "exam be easy", "lunch be good", "class be fun"]
        ],
        *[f"{p} be late, so {p} run fast." for p in PRON],
        *[f"{p} be tired, so {p} go home." for p in PRON],
        *[f"{p} be tired, but {p} practice hard." for p in PRON],
        *[f"{p} like school because {r}." for p in PRON for r in ["class be fun", "friend be kind", "teacher be kind"]],
        *[f"{p} study hard because {e} be difficult." for p in PRON for e in ["exam", "test"]],
        *[f"my friend and i {f} {vp}." for f in FREQ for vp in VP],
        "teacher ask question and student answer well.",
    ]
    return sentences


def template_j() -> list[str]:
    sentences = [
        *[
            f"can {s} {vp} {loc} {t}?"
            for s in ["we", "i", "they"]
            for vp, loc in VP_LOC
            for t in ["now", "today", "together"]
            if (s, t) != ("i", "together")
        ],
        *[f"can you help me with {s} homework?" for s in SUBJECTS],
        "can you help me with this question?",
        *[f"can you share your {x} with me?" for x in ["book", "computer", "lunch", "notebook", "paper", "pen"]],
        *[f"do you want to {vp} {t}?" for vp in VP + ["walk home"] for t in ["now", "today", "together"]],
        *[f"will you {vp} with me tomorrow?" for vp in VP + ["walk home"]],
    ]
    return sentences


def template_k() -> list[str]:
    items = ["pen", "paper", "notebook", "book"]
    sentences = [
        *[
            f"{p} bring {a} and {b} to {d}"
            for p in PRON
            for a, b in itertools.permutations(items, 2)
            for d in ["class", "school"]
        ],
        *product(PRON, ["need new"], ["notebook", "pen"], ["for"], SUBJECTS, ["test", "homework"]),
        *[
            f"{p} sit {where} {o} in {s} class"
            for p in PRON
            for where in ["behind", "by", "near"]
            for o in ["him", "them", "us"]
            for s in SUBJECTS
            if o != OBJECT[p] and (p, o) != ("i", "us")
        ],
        *[f"{p} write on paper with new pen" for p in PRON],
        *[
            f"{p} forget {POSSESSIVE[p]} {x} at home {t}"
            for p in PRON
            for x in ["bag", "book", "computer", "lunch", "notebook", "pen"]
            for t in ["today", "yesterday"]
        ],
        *product(
            ["my", "your", "his", "her", "our", "their"],
            ["bag", "notebook", "paper", "pen", "book"],
            ["be"],
            ["on", "under"],
            ["chair", "desk"],
            ["in"],
            ["classroom", "library"],
        ),
    ]
    return [t + "." for t in sentences]


def template_l() -> list[str]:
    sentences = [
        *product(S1 + ["we", "they"], ["go to school early every morning"]),
        *product(S1, FREQ, ["go to cafeteria during break"]),
        *product(
            S1,
            ["walk"],
            ["around", "through"],
            ["gym", "library", "school", "cafeteria"],
            ["with"],
            ["my friend", "new student"],
        ),
        *product(S2 + ["every student"], ["run into"], ["classroom", "gym"], ["before"], ["class", "practice", "test"]),
        *product(S1, ["walk around school during lunch break"]),
        *product(["we", "they"], ["walk home from school"], ["after class", "after practice", "every day"]),
    ]
    return [t + "." for t in sentences]


def template_m() -> list[str]:
    learners = [s for s in S1 if s != "senior"]
    sentences = [
        *product(S1, ["finish"], SUBJECTS, ["homework"], ["at home", "in library"], ["yesterday"]),
        *product(learners, ["learn"], SUBJECTS, ["from senior every day"]),
        *product(S1, ["listen to teacher during"], SUBJECTS, ["lesson"]),
        *product(S1, ["run fast in gym every day"]),
        *product(S1, ["talk about"], ["club", "festival", "sport", "game", "exam", "test"], ["over lunch today"]),
        *product(S1, ["will join"], SUBJECTS + ["sport"], ["club next week"]),
        *product(["everyone be"], ["excited", "happy"], ["about school festival"], ["today", "tomorrow"]),
        *[f"everyone {vp} {loc} together today" for vp, loc in VP_LOC if loc != "at home"],
        "everyone clean classroom after lunch together today",
        *product(S1, ["answer question well in"], SUBJECTS, ["class"]),
        *product(PRON, ["listen well in"], SUBJECTS, ["class today"]),
        *[
            f"{p} share {x} with {o} {loc}"
            for p in PRON
            for x in ["notebook", "pen"]
            for o in ["him", "them", "us"]
            for loc in ["at school", "in library"]
            if o != OBJECT[p] and (p, o) != ("i", "us")
        ],
        *product(S1, ["speak english well in english class"]),
        *product([s for s in S2 if s != "our class"], ["join"], SUBJECTS + ["sport"], ["club last week"]),
        *product(["our teacher", "smart student"], FREQ, ["clean"], ["chair", "desk"], ["after"], ["lunch", "school"]),
        *product(["parent talk with teacher about"], ["exam", "festival"], ["today", "yesterday"]),
        *product(["parent visit"], ["classroom", "school"], ["during festival"], ["last", "next"], ["week"]),
        *product(["senior speak english with"], ["them", "us"], ["every day"]),
        *product(["senior teach us new"], ["game", "song"], ["after"], ["practice", "school"]),
    ]
    return [t + "." for t in sentences]


TEMPLATES = {
    "A_freq_vp_loc": template_a,
    "B_vp_loc_time": template_b,
    "C_s2_freq_vp_time": template_c,
    "D_will_tomorrow": template_d,
    "E_s2_vp_loc_t1": template_e,
    "F_neg": template_f,
    "G_teacher": template_g,
    "H_be_adj": template_h,
    "I_conj": template_i,
    "J_question": template_j,
    "K_object": template_k,
    "L_move": template_l,
    "M_action": template_m,
}


def words_of(text: str) -> list[str]:
    return text.replace(",", "").replace(".", "").replace("?", "").split()


def allocate(base_counts: Counter[str], capacity: dict[str, int], n_new: int) -> dict[str, int]:
    """新しく足す文の数を、1k の比率で各テンプレートに配る。上限に達したテンプレートの余りは残りに配り直す。"""
    quota = {t: 0 for t in TEMPLATES}
    open_templates = set(TEMPLATES)
    remaining = n_new
    while remaining > 0 and open_templates:
        weight = sum(base_counts[t] for t in open_templates)
        for t in sorted(open_templates):
            share = max(1, round(remaining * base_counts[t] / weight))
            quota[t] += min(share, capacity[t] - quota[t])
        remaining = n_new - sum(quota.values())
        open_templates = {t for t in open_templates if quota[t] < capacity[t]}
    while remaining < 0:
        t = max(quota, key=lambda name: quota[name])
        quota[t] -= 1
        remaining += 1
    return quota


def main() -> None:
    vocab = set(json.loads(VOCAB_PATH.read_text(encoding="utf-8"))["vocab"])
    base_rows = [json.loads(line) for line in BASE_PATH.read_text(encoding="utf-8").splitlines() if line]
    base_texts = {tuple(words_of(r["text"])) for r in base_rows}
    base_counts = Counter(r["template"] for r in base_rows)

    candidates: dict[str, list[str]] = {}
    for name, make in TEMPLATES.items():
        texts = sorted(set(make()))
        for text in texts:
            words = words_of(text)
            assert len(words) == 7, text
            assert set(words) <= vocab, (text, set(words) - vocab)
        candidates[name] = [t for t in texts if tuple(words_of(t)) not in base_texts]

    capacity = {name: len(texts) for name, texts in candidates.items()}
    quota = allocate(base_counts, capacity, TOTAL - len(base_rows))

    rng = random.Random(SEED)
    new_rows = [
        {"text": text, "template": name} for name in TEMPLATES for text in rng.sample(candidates[name], quota[name])
    ]
    rng.shuffle(new_rows)
    for size, total in SIZES.items():
        rows = base_rows + new_rows[: total - len(base_rows)]
        path = DATA_DIR / f"school_{size}.jsonl"
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        print(f"wrote {len(rows)} sentences to {path.name} (1k {len(base_rows)} + new {len(rows) - len(base_rows)})")

    for name in TEMPLATES:
        print(f"  {name:20s} 1k={base_counts[name]:4d} new={quota[name]:5d} candidates={capacity[name]:5d}")


if __name__ == "__main__":
    main()
