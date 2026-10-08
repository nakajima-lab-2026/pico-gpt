from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from lib.tensor import Parameter, Tensor


class Module(ABC):
    # __call__を定義すると戻り値の型がAnyにならざるを得ないのでやらない。

    @abstractmethod
    def forward(self, *args: Any, **kwargs: Any) -> Any: ...

    def parameters(self) -> list[Parameter]:
        params: list[Parameter] = []
        seen: set[int] = {id(self)}

        def collect(value: Any) -> None:
            if isinstance(value, Parameter):
                if id(value) not in seen:
                    seen.add(id(value))
                    params.append(value)
            elif isinstance(value, Module):
                if id(value) not in seen:
                    seen.add(id(value))
                    for child in vars(value).values():
                        collect(child)
            elif isinstance(value, (list, tuple)):
                for child in value:
                    collect(child)
            elif isinstance(value, dict):
                for child in value.values():
                    collect(child)

        for value in vars(self).values():
            collect(value)

        return params

    def zero_grad(self) -> None:
        for p in self.parameters():
            p.grad.fill(0)


class Linear(Module):
    weight: Parameter
    bias: Parameter

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rng: np.random.Generator | None = None,
    ) -> None:
        if rng is None:
            rng = np.random.default_rng()
        scale = 1.0 / np.sqrt(in_features)
        self.weight = Parameter(
            rng.normal(
                0.0,
                scale,
                size=(in_features, out_features),
            )
        )
        self.bias = Parameter(np.zeros(out_features))

    def forward(self, x: Tensor) -> Tensor:
        return x @ self.weight + self.bias


class NonBiasedLinear(Module):
    """列ベクトルの線形写像 y = W x。x: (..., in, T)、W: (out, in)。

    モデルのQ/K/V/Oに使う。既存の行形式LinearのAPIは維持する。
    初期化はLinearと同じ平均0・標準偏差1/√inの分布を用いる。
    """

    weight: Parameter

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rng: np.random.Generator | None = None,
    ) -> None:
        if rng is None:
            rng = np.random.default_rng()
        self.weight = Parameter(rng.normal(0.0, 1.0 / np.sqrt(in_features), size=(out_features, in_features)))

    def forward(self, x: Tensor) -> Tensor:
        return self.weight @ x


class ColumnLinear(NonBiasedLinear):
    """教材1.1/2.6/2.8/2.9の列ベクトル写像 y_i = W x_i + b。FFN・語彙出力用。"""

    bias: Parameter

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rng: np.random.Generator | None = None,
    ) -> None:
        super().__init__(in_features, out_features, rng)
        self.bias = Parameter(np.zeros(out_features))

    def forward(self, x: Tensor) -> Tensor:
        # bは教材と同じout成分のベクトル。位置T・文Mに共有して加えるため列にする。
        return super().forward(x) + self.bias.reshape(-1, 1)
