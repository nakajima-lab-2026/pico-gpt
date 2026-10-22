from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from decoder import Config, SchoolDecoder
from train import DATA_DIR, evaluate, iterate_minibatches, load_dataset, train_step, weight_norm

SIZES = ["1k", "5k", "10k"]
DECAYS = [0.0, 0.01]


def decay_name(weight_decay: float) -> str:
    return "no_decay" if weight_decay == 0 else f"decay_{weight_decay:g}"


def run(size: str, weight_decay: float, out_dir: Path) -> None:
    """valの損失が`patience`回続けて最小を更新しなくなるまで学習し、最小時と停止時の重みと推移を書き出す"""
    rng = np.random.default_rng(0)
    words, train_sentences, val_sentences = load_dataset(rng, size)

    # 設定はtrain.pyと独立に、データ量とweight decayだけを変えて比べる。評価と停止はデータ量によらずstep数で揃える
    d_model = 32
    n_heads = 4
    config = Config(
        words=words,
        seq_len=train_sentences.shape[-1] - 1,
        d_model=d_model,
        n_heads=n_heads,
        d_k=d_model // n_heads,
        d_v=d_model // n_heads,
        d_ff=4 * d_model,
        n_layers=2,
    )
    batch_size = 100
    learning_rate = 0.1
    eval_every = 50
    patience = 20
    max_steps = 30000

    model = SchoolDecoder(config, rng=rng)
    steps_per_epoch = -(-len(train_sentences) // batch_size)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"[{size} {decay_name(weight_decay)}]"
    print(f"{tag} train={len(train_sentences)} val={len(val_sentences)} steps_per_epoch={steps_per_epoch}")

    history: list[dict[str, float]] = []
    best = {"step": 0, "val_nll": float("inf")}
    step = 0
    bad = 0

    def measure() -> None:
        nonlocal best, bad
        record = {
            "step": step,
            "epoch": step / steps_per_epoch,
            "train_nll": evaluate(model, train_sentences),
            "val_nll": evaluate(model, val_sentences),
            "weight_norm": weight_norm(model),
        }
        history.append(record)
        print(f"{tag} step={step:5d} train_nll={record['train_nll']:.4f} val_nll={record['val_nll']:.4f}", flush=True)
        if record["val_nll"] < best["val_nll"]:
            best = record
            bad = 0
            model.save(out_dir / "weights_best.npz")
        else:
            bad += 1

    measure()
    while bad < patience and step < max_steps:
        for batch in iterate_minibatches(train_sentences, batch_size, rng):
            train_step(model, batch, learning_rate, weight_decay)
            step += 1
            if step % eval_every == 0:
                measure()
                if bad >= patience or step >= max_steps:
                    break

    model.save(out_dir / "weights_last.npz")
    summary = {
        "dataset": size,
        "weight_decay": weight_decay,
        "n_train": len(train_sentences),
        "n_val": len(val_sentences),
        "d_model": d_model,
        "n_heads": n_heads,
        "d_ff": config.d_ff,
        "n_layers": config.n_layers,
        "n_parameters": sum(p.data.size for p in model.parameters()),
        "steps_per_epoch": steps_per_epoch,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "eval_every": eval_every,
        "patience": patience,
        "max_steps": max_steps,
        "best": best,
        "stopped_step": step,
        "stopped_by": "patience" if bad >= patience else "max_steps",
        "history": history,
    }
    (out_dir / "history.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"{tag} best step={best['step']} val_nll={best['val_nll']:.4f}, stopped at step={step} -> {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="データ量とweight decayごとに学習し、valの損失が最小になる学習回数を比べる"
    )
    parser.add_argument("sizes", nargs="*", choices=SIZES, help="学習するデータ量。省略時は全部")
    parser.add_argument("--decay", type=float, nargs="*", help="weight decay。省略時は0と0.01")
    parser.add_argument("--out", type=Path, default=DATA_DIR / "runs", help="書き出し先")
    args = parser.parse_args()
    for size in args.sizes or SIZES:
        for weight_decay in args.decay if args.decay is not None else DECAYS:
            run(size, weight_decay, args.out / size / decay_name(weight_decay))


if __name__ == "__main__":
    main()
