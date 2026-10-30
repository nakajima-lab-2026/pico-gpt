# pyright: reportMissingImports=false, reportMissingModuleSource=false
"""自前の LoRA と mlx-lm の答え合わせ用に、学習の1歩目の値を書き出す

train.py と同じ seed・同じ手順で LoRA を差し込み、学習データの1例目について
- 損失と、全部の LoRA の A・B の初期値（adapters/init/、全体で比べる用）
- 最後の層（25 層目）の self_attn.q_proj について、入力 x・A・B・出力に戻る勾配 G・A と B の勾配
  （data/layer_check.npz、層1つで比べる用。元の重み W はモデルから読めるので入れない。mlx の Linear の weight は (出力, 入力) の形で y = x Wᵀ）
を書き出す。数理ノートの式なら、grad_B = scale · (x A)ᵀ G、grad_A = scale · xᵀ (G Bᵀ) で、初期値は B = 0 なので grad_A = 0 になる

uv run dump_layer.py
"""

from __future__ import annotations

import types
from typing import Any, cast

import mlx.core as mx
import numpy as np
import yaml
from common import ADAPTERS_DIR, APP_DIR, DATA_DIR, read_jsonl
from mlx import nn
from mlx.utils import tree_flatten
from mlx_lm.lora import CONFIG_DEFAULTS
from mlx_lm.tuner.datasets import ChatDataset
from mlx_lm.tuner.lora import LoRALinear
from mlx_lm.tuner.trainer import default_loss
from mlx_lm.tuner.utils import linear_to_lora_layers
from mlx_lm.utils import load, save_config


def main() -> None:
    config = yaml.safe_load((APP_DIR / "lora_config.yaml").read_text(encoding="utf-8"))
    args = types.SimpleNamespace(**{**CONFIG_DEFAULTS, **config})
    loaded = load(args.model)
    model, tokenizer = loaded[0], loaded[1]

    # train_model と同じ順番：seed → 全体を凍結 → LoRA を差し込む（A の乱数はここで決まる）
    mx.random.seed(args.seed)
    model.freeze()
    linear_to_lora_layers(model, args.num_layers, args.lora_parameters)

    example = read_jsonl(DATA_DIR / "kansai" / "train.jsonl")[0]
    tokens, offset = ChatDataset([example], cast(Any, tokenizer), mask_prompt=args.mask_prompt).process(example)
    batch = mx.array([tokens])
    lengths = mx.array([[offset, len(tokens)]])

    target = cast(Any, model).layers[-1].self_attn.q_proj  # model の型は nn.Module（Gemma 3 の layers を知らない）
    assert isinstance(target, LoRALinear)
    captured = {}
    original_call = LoRALinear.__call__

    def call_with_probe(self, x):
        y = original_call(self, x)
        if self is target:
            captured["x"] = x
            # 出力に 0 を足す「探り」。これの勾配が、出力に戻ってきた勾配 G になる
            return y + self.probe
        return y

    target.probe = mx.zeros((1, len(tokens) - 1, target.lora_b.shape[1]), dtype=mx.bfloat16)
    LoRALinear.__call__ = call_with_probe
    try:
        loss_and_grad = nn.value_and_grad(model, lambda m, b, l: default_loss(m, b, l)[0])
        loss, grads = loss_and_grad(model, batch, lengths)
        mx.eval(loss, grads)
    finally:
        LoRALinear.__call__ = original_call
    # 勾配の名前は「model.layers.25.self_attn.q_proj.lora_a」のような形（Gemma 3 は model の下に layers がある）
    prefix = f"layers.{len(cast(Any, model).layers) - 1}.self_attn.q_proj."
    flat = dict(tree_flatten(grads))
    target_grads = {k.rsplit(".", 1)[1]: v for k, v in flat.items() if prefix in k}
    del target.probe

    def f32(a):
        return np.array(a.astype(mx.float32))

    np.savez_compressed(
        DATA_DIR / "layer_check.npz",
        tokens=np.array(tokens),
        offset=offset,
        loss=f32(loss),
        scale=target.scale,
        x=f32(captured["x"]),
        lora_a=f32(target.lora_a),
        lora_b=f32(target.lora_b),
        G=f32(target_grads["probe"]),
        grad_lora_a=f32(target_grads["lora_a"]),
        grad_lora_b=f32(target_grads["lora_b"]),
    )

    # 全体で比べる用：A・B の初期値を mlx-lm と同じ形式で（重みなのでコミットしない）
    init_dir = ADAPTERS_DIR / "init"
    init_dir.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(init_dir / "adapters.safetensors"), dict(tree_flatten(model.trainable_parameters())))
    save_config(vars(args), init_dir / "adapter_config.json")
    print(f"loss={loss.item():.4f} offset={offset} tokens={len(tokens)} -> {DATA_DIR / 'layer_check.npz'}, {init_dir}")


if __name__ == "__main__":
    main()
