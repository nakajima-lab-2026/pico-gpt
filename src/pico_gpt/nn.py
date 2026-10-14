from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any

import numpy as np

from pico_gpt.tensor import Parameter, Tensor


class Module(ABC):
    # __call__を定義すると戻り値の型がAnyにならざるを得ないのでやらない。

    @abstractmethod
    def forward(self, *args: Any, **kwargs: Any) -> Any: ...

    def named_parameters(self) -> list[tuple[str, Parameter]]:
        """属性名を`.`で繋いだ名前（例: `blocks.0.attn.W_o.weight`）とParameterの組。共有されたParameterは最初の名前で1度だけ返す"""
        named: list[tuple[str, Parameter]] = []
        _collect_parameters("", self, set(), named)
        return named

    def parameters(self) -> list[Parameter]:
        return [p for _, p in self.named_parameters()]

    def state_dict(self) -> dict[str, np.ndarray]:
        return {name: p.data for name, p in self.named_parameters()}

    def load_state_dict(self, state: Mapping[str, np.ndarray]) -> None:
        params = dict(self.named_parameters())
        if set(params) != set(state):
            raise ValueError(f"missing={set(params) - set(state)} unexpected={set(state) - set(params)}")
        for name, p in params.items():
            if state[name].shape != p.shape:
                raise ValueError(f"{name}: expected shape {p.shape}, got {state[name].shape}")
            p.data = np.asarray(state[name], dtype=np.float32)

    def zero_grad(self) -> None:
        for p in self.parameters():
            p.grad.fill(0)


def _collect_parameters(name: str, value: Any, seen: set[int], named: list[tuple[str, Parameter]]) -> None:
    if isinstance(value, Parameter):
        if id(value) not in seen:
            seen.add(id(value))
            named.append((name, value))
    elif isinstance(value, Module):
        if id(value) not in seen:
            seen.add(id(value))
            for key, child in vars(value).items():
                _collect_parameters(f"{name}.{key}" if name else key, child, seen, named)
    elif isinstance(value, (list, tuple)):
        for i, child in enumerate(value):
            _collect_parameters(f"{name}.{i}", child, seen, named)
    elif isinstance(value, dict):
        for key, child in value.items():
            _collect_parameters(f"{name}.{key}", child, seen, named)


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
