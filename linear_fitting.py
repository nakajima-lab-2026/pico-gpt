from __future__ import annotations

import numpy as np

from lib.nn import Linear
from lib.tensor import Tensor


def main() -> None:
    # X（データセット）からYへの線形変換のパラメーターを学習する例
    rng = np.random.default_rng(777)
    batch_size = 256
    in_features = 3
    out_features = 2

    x_data = rng.normal(size=(batch_size, in_features)).astype(np.float32)
    true_weight = np.array(
        [
            [2.0, -1.0],
            [0.5, 3.0],
            [-2.0, 1.5],
        ],
        dtype=np.float32,
    )
    true_bias = np.array([0.7, -0.2], dtype=np.float32)
    y_data = x_data @ true_weight + true_bias
    # x_dataとy_dataだけを使ってtrue_weightとtrue_biasを復元したい

    x = Tensor(x_data)
    target = Tensor(y_data)
    model = Linear(in_features=in_features, out_features=out_features, rng=rng)

    learning_rate = 0.05
    for step in range(301):
        pred = model.forward(x)
        diff = pred - target
        loss = (diff**2).mean()

        model.zero_grad()
        loss.backward()

        # SGD
        for p in model.parameters():
            p.data -= learning_rate * p.grad

        if step % 50 == 0:
            print(f"step={step:3d} loss={float(loss.data):.8f}")

    print("\nlearned weight:")
    print(model.weight.data)
    print("\ntrue weight:")
    print(true_weight)
    print("\nlearned bias:")
    print(model.bias.data)
    print("\ntrue bias:")
    print(true_bias)


if __name__ == "__main__":
    main()
