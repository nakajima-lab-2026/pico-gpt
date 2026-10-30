# pyright: reportMissingImports=false, reportMissingModuleSource=false
"""LoRA で学習する。中身は mlx-lm の LoRA の学習（mlx_lm.lora --train と同じ）で、損失の推移を results/ に書き出す

uv run train.py kansai    # 関西弁の答えで学習 → adapters/kansai/
uv run train.py standard  # 標準語の答えで学習（忘却の対照）→ adapters/standard/
"""

from __future__ import annotations

import argparse
import json
import types
from typing import Any, cast

import numpy as np
import yaml
from common import ADAPTERS_DIR, APP_DIR, DATA_DIR, RESULTS_DIR
from mlx_lm.lora import CONFIG_DEFAULTS, train_model
from mlx_lm.tuner.callbacks import TrainingCallback
from mlx_lm.tuner.datasets import load_dataset
from mlx_lm.utils import load


class LossLog(TrainingCallback):
    """mlx-lm が報告する train / val の損失を jsonl に1行ずつ書く"""

    def __init__(self, path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("", encoding="utf-8")

    def write(self, row: dict) -> None:
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

    def on_train_loss_report(self, train_info: dict) -> None:
        self.write({"kind": "train", "iteration": train_info["iteration"], "loss": float(train_info["train_loss"])})

    def on_val_loss_report(self, val_info: dict) -> None:
        self.write({"kind": "val", "iteration": val_info["iteration"], "loss": float(val_info["val_loss"])})


def main() -> None:
    parser = argparse.ArgumentParser(description="LoRA で学習する")
    parser.add_argument("name", choices=["kansai", "standard"], help="学習データ（data/<name>/）")
    args = parser.parse_args()

    config = yaml.safe_load((APP_DIR / "lora_config.yaml").read_text(encoding="utf-8"))
    settings = {**CONFIG_DEFAULTS, **config}
    settings["data"] = str(DATA_DIR / args.name)
    settings["adapter_path"] = str(ADAPTERS_DIR / args.name)
    run_args = types.SimpleNamespace(**settings)

    # mlx_lm.lora.run と同じ順番（seed → モデル → データ → 学習）。run は渡した callback を上書きするので使わない
    np.random.seed(run_args.seed)
    loaded = load(run_args.model)
    model, tokenizer = loaded[0], loaded[1]
    # mlx_lm.lora.run も TokenizerWrapper をそのまま渡している（型注釈が PreTrainedTokenizer なだけ）
    train_set, valid_set, _ = load_dataset(run_args, cast(Any, tokenizer))
    train_model(run_args, model, train_set, valid_set, LossLog(RESULTS_DIR / f"loss_{args.name}.jsonl"))


if __name__ == "__main__":
    main()
