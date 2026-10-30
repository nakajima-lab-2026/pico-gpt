# pyright: reportMissingImports=false, reportMissingModuleSource=false
"""評価用の質問（学習に使っていない40問）を条件ごとに答えさせ、関西弁率と正答率を数える

補助に、先頭の「ほな」を除いた関西弁率、関西弁の濃さ（100字あたりの印の数）、標準語の語尾（だよ・でしょ・です・ます）が混ざる割合、
関西以外の方言（やけん・じゃろ など）の割合も数える

条件（どれも greedy、質問の後ろに「2〜3文で短く答えてください。」）
  1   生徒・指示なし                      出発点
  2   生徒・関西弁の指示                  プロンプトでできること（生徒自身）
  2t  教師・関西弁の指示                  教師データの質（参考）
  3   生徒＋関西弁 LoRA・指示なし         口調が重みに入ったか
  4   生徒＋関西弁 LoRA・標準語の指示     焼き込んだ口調を指示で上書きできるか
  5   生徒＋標準語 LoRA・指示なし         忘却の対照（同じ質問で学習しただけで正答率が変わるか）
"""

from __future__ import annotations

import argparse
import json
import re

from common import (
    ADAPTERS_DIR,
    KANSAI_INSTRUCTION,
    RESULTS_DIR,
    STANDARD_INSTRUCTION,
    STUDENT,
    TEACHER,
    ask,
    contains_answer,
    has_standard_ending,
    is_kansai,
    is_other_dialect,
    kansai_density,
    load_model,
    load_questions,
    read_jsonl,
    write_jsonl,
)

# 1B は関西弁を指示されると先頭に「ほな、」を付けるだけのことが多い。その1語だけで関西弁と数えない判定も出す
HONA = re.compile(r"^[\s「]*ほな[、,]?\s*")

CONDITIONS = [
    # (条件, モデル, アダプタ, 指示)
    ("1", STUDENT, None, None),
    ("2", STUDENT, None, KANSAI_INSTRUCTION),
    ("2t", TEACHER, None, KANSAI_INSTRUCTION),
    ("3", STUDENT, "kansai", None),
    ("4", STUDENT, "kansai", STANDARD_INSTRUCTION),
    ("5", STUDENT, "standard", None),
]


def judge(answer: str, finish: str, q: dict) -> dict:
    """答え1つの判定。「ほな、」だけで関西弁と判定されないよう、先頭の「ほな」を除いた判定も付ける"""
    return {
        "finish": finish,
        "kansai": is_kansai(answer),
        "kansai_without_hona": is_kansai(HONA.sub("", answer)),
        "kansai_density": kansai_density(answer),
        "standard_ending": has_standard_ending(answer),
        "other_dialect": is_other_dialect(answer),
        "correct": contains_answer(answer, q["answer"]) if q["kind"] == "fixed" else None,
    }


def summarize(rows: list[dict]) -> None:
    summary = []
    for condition, *_ in CONDITIONS:
        in_condition = [r for r in rows if r["condition"] == condition]
        fixed = [r for r in in_condition if r["kind"] == "fixed"]
        n = len(in_condition)
        summary.append(
            {
                "condition": condition,
                "kansai_rate": sum(r["kansai"] for r in in_condition) / n,
                "kansai_without_hona_rate": sum(r["kansai_without_hona"] for r in in_condition) / n,
                "kansai_density": sum(r["kansai_density"] for r in in_condition) / n,
                "standard_ending_rate": sum(r["standard_ending"] for r in in_condition) / n,
                "other_dialect_rate": sum(r["other_dialect"] for r in in_condition) / n,
                "correct_rate": sum(r["correct"] for r in fixed) / len(fixed),
                "cut_off_rate": sum(r["finish"] == "length" for r in in_condition) / n,
                "n": n,
            }
        )
    (RESULTS_DIR / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print("condition  kansai  no_hona  density  standard_end  other  correct  cut_off")
    for s in summary:
        print(
            f"{s['condition']:>9}  {s['kansai_rate']:6.0%}  {s['kansai_without_hona_rate']:7.0%}  {s['kansai_density']:7.2f}"
            f"  {s['standard_ending_rate']:12.0%}  {s['other_dialect_rate']:5.0%}  {s['correct_rate']:7.0%}"
            f"  {s['cut_off_rate']:7.0%}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="評価の質問を条件ごとに答えさせて数える")
    parser.add_argument("--rejudge", action="store_true", help="生成し直さず、results/answers.jsonl の答えを判定し直す")
    questions = {q["id"]: q for q in load_questions() if q["split"] == "test"}
    if parser.parse_args().rejudge:
        rows = [
            {
                **{k: r[k] for k in ("condition", "id", "kind", "question", "answer")},
                **judge(r["answer"], r["finish"], questions[r["id"]]),
            }
            for r in read_jsonl(RESULTS_DIR / "answers.jsonl")
        ]
    else:
        rows = []
        loaded_key, model, tokenizer = None, None, None
        for condition, name, adapter, instruction in CONDITIONS:
            if loaded_key != (name, adapter):
                model, tokenizer = load_model(name, ADAPTERS_DIR / adapter if adapter else None)
                loaded_key = (name, adapter)
            for q in questions.values():
                answer, finish = ask(model, tokenizer, q["question"], instruction)
                rows.append(
                    {
                        "condition": condition,
                        "id": q["id"],
                        "kind": q["kind"],
                        "question": q["question"],
                        "answer": answer,
                        **judge(answer, finish, q),
                    }
                )
            print(f"condition {condition} done", flush=True)
    write_jsonl(RESULTS_DIR / "answers.jsonl", rows)
    summarize(rows)


if __name__ == "__main__":
    main()
