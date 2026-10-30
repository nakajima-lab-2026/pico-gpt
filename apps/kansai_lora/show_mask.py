# pyright: reportMissingImports=false, reportMissingModuleSource=false
"""学習データの1例をトークンに戻し、どのトークンで損失を測るかを見る（mask_prompt あり・なし）

uv run show_mask.py          # data/kansai/train.jsonl の1例目
uv run show_mask.py 3        # 4例目
"""

from __future__ import annotations

import sys
from typing import Any, cast

from common import DATA_DIR, STUDENT, read_jsonl
from mlx_lm.tuner.datasets import ChatDataset
from mlx_lm.utils import load


def main() -> None:
    index = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    example = read_jsonl(DATA_DIR / "kansai" / "train.jsonl")[index]
    tokenizer = load(STUDENT)[1]
    for mask_prompt in (True, False):
        tokens, offset = ChatDataset([example], cast(Any, tokenizer), mask_prompt=mask_prompt).process(example)
        # 学習は tokens[:-1] を入力に tokens[1:] を当てる。位置 t の予測の正解は tokens[t]（t >= 1）
        # mlx-lm の default_loss は「正解のトークンの位置 t が offset 以上」のところだけを数える
        print(f"\n## mask_prompt={mask_prompt}  offset={offset}  tokens={len(tokens)}")
        print("[ ] は損失に入らない（入力として読むだけ）、< > は当てる対象で損失に入る")
        pieces = []
        for t, token_id in enumerate(tokens):
            piece = tokenizer.decode([token_id]).replace("\n", "\\n")
            in_loss = t >= 1 and t >= offset
            pieces.append(f"<{piece}>" if in_loss else f"[{piece}]")
        print("".join(pieces))
        print(f"損失に入るトークン: {sum(1 for t in range(1, len(tokens)) if t >= offset)} / {len(tokens) - 1}")


if __name__ == "__main__":
    main()
