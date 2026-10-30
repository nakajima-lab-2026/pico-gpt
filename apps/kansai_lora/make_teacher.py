# pyright: reportMissingImports=false, reportMissingModuleSource=false
"""教師データを作る。教師モデルに学習用・検証用の質問を2通りで答えさせる

- 関西弁：関西弁の指示つきで答えさせ、関西弁の手がかりが無い答えは捨てる → data/kansai/
- 標準語：指示なしで答えさせる（忘却の対照の LoRA 用）→ data/standard/

どちらも、max_tokens で切れた答え、外国語の文字（4B が時々混ぜる「꺼내」「věcí」など）を含む答え、
答えが決まる問題で教師が間違えた答え（誤答で学習すると正答率の変化の原因が分からなくなる）は捨てる。
関西弁では、関西以外の方言（「やけん」「じゃろ」など）を含む答えと、人が読んで崩れていた・誤っていた答え（data/drop_ids.json に理由つき）も捨てる。
標準語は関西弁で残ったのと同じ質問だけにする（学習データの量と質問をそろえ、方言だけが違う対照にする）

どちらも学習データには指示を入れず「質問 → 答え」の組にする。プロンプトの指示の効果を重みに移す（コンテキスト蒸留の形）

uv run make_teacher.py             # 生成して振り分ける（4B で 25 分ほど）
uv run make_teacher.py --refilter  # 生成し直さず、data/teacher_answers.jsonl を今の関西弁の判定で振り分け直す
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import re
import time

from common import (
    DATA_DIR,
    KANSAI_INSTRUCTION,
    MAX_TOKENS,
    SUFFIX,
    TEACHER,
    ask,
    contains_answer,
    is_kansai,
    is_other_dialect,
    load_model,
    load_questions,
    read_jsonl,
    user_message,
    write_jsonl,
)

# 日本語の文字・ASCII・全角記号以外（ハングル・アラビア文字・タイ文字・ダイアクリティカルマーク付きのラテン文字など）
FOREIGN = re.compile(r"[^\u0000-\u007f\u2010-\u2027\u2100-\u214f\u3000-\u30ff\u31f0-\u31ff\u4e00-\u9fff\uff00-\uffef]")


def usable(row: dict, answer: str, finish: str) -> bool:
    if finish != "stop" or FOREIGN.search(answer):
        return False
    return row["kind"] != "fixed" or contains_answer(answer, row["answer"])


def to_chat(question: str, answer: str) -> dict:
    """mlx-lm の会話の形式。user には関西弁の指示を入れない"""
    return {
        "messages": [
            {"role": "user", "content": user_message(question, None)},
            {"role": "assistant", "content": answer},
        ]
    }


def write_training_data(rows: list[dict]) -> None:
    """関西弁の判定を付け直し、関西弁・標準語のどちらの答えも使える質問だけを、学習・検証の jsonl に振り分ける"""
    for r in rows:
        r["kansai_hit"] = is_kansai(r["kansai"])
        r["standard_hit"] = is_kansai(r["standard"])
    write_jsonl(DATA_DIR / "teacher_answers.jsonl", rows)
    drop_ids = set(json.loads((DATA_DIR / "drop_ids.json").read_text(encoding="utf-8")))
    for split in ("train", "valid"):
        in_split = [r for r in rows if r["split"] == split]
        kept = [
            r
            for r in in_split
            if r["kansai_hit"]
            and not is_other_dialect(r["kansai"])
            and r["id"] not in drop_ids
            and usable(r, r["kansai"], r["kansai_finish"])
            and usable(r, r["standard"], r["standard_finish"])
        ]
        write_jsonl(DATA_DIR / "kansai" / f"{split}.jsonl", [to_chat(r["question"], r["kansai"]) for r in kept])
        write_jsonl(DATA_DIR / "standard" / f"{split}.jsonl", [to_chat(r["question"], r["standard"]) for r in kept])
        print(f"{split}: {len(in_split)} questions -> {len(kept)} (kansai and standard)")


def generate() -> None:
    questions = [q for q in load_questions() if q["split"] in ("train", "valid")]
    model, tokenizer = load_model(TEACHER)
    rows = []
    start = time.perf_counter()
    for i, q in enumerate(questions, 1):
        kansai, kansai_finish = ask(model, tokenizer, q["question"], KANSAI_INSTRUCTION)
        standard, standard_finish = ask(model, tokenizer, q["question"], None)
        rows.append(
            {
                **q,
                "kansai": kansai,
                "kansai_finish": kansai_finish,
                "kansai_hit": is_kansai(kansai),
                "standard": standard,
                "standard_finish": standard_finish,
                "standard_hit": is_kansai(standard),
            }
        )
        print(
            f"{i}/{len(questions)} {q['id']} kansai={rows[-1]['kansai_hit']} {time.perf_counter() - start:.0f}s",
            flush=True,
        )

    write_training_data(rows)

    info = {
        "teacher": TEACHER,
        "kansai_instruction": KANSAI_INSTRUCTION,
        "suffix": SUFFIX,
        "max_tokens": MAX_TOKENS,
        "sampling": "greedy (temp 0)",
        "mlx": importlib.metadata.version("mlx"),
        "mlx_lm": importlib.metadata.version("mlx-lm"),
        "seconds": round(time.perf_counter() - start),
    }
    (DATA_DIR / "teacher_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="教師データを作る")
    parser.add_argument("--refilter", action="store_true", help="生成し直さず、保存済みの答えを振り分け直す")
    if parser.parse_args().refilter:
        write_training_data(read_jsonl(DATA_DIR / "teacher_answers.jsonl"))
    else:
        generate()


if __name__ == "__main__":
    main()
