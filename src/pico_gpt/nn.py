from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from pico_gpt.tensor import Parameter, Tensor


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
    bias: Parameter | None

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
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
        self.bias = Parameter(np.zeros(out_features)) if bias else None

    def forward(self, x: Tensor) -> Tensor:
        y = x @ self.weight
        if self.bias is None:
            return y
        return y + self.bias
