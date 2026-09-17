from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike


def unbroadcast(
    grad: np.ndarray,
    shape: tuple[int, ...],
) -> np.ndarray:
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)

    for axis, size in enumerate(shape):
        if size == 1:
            grad = grad.sum(axis=axis, keepdims=True)

    return grad.reshape(shape)


class Tensor:
    data: np.ndarray
    grad: np.ndarray
    _prev: set[Tensor]
    _op: str
    _backward: Callable[[], None]

    def __init__(
        self,
        data: ArrayLike,
        _children: tuple[Tensor, ...] = (),
        _op: str = "",
    ) -> None:
        self.data = np.asarray(data, dtype=np.float32)
        self.grad = np.zeros_like(self.data, dtype=np.float32)

        self._prev = set(_children)
        self._op = _op
        self._backward = lambda: None

    def __repr__(self) -> str:
        return f"=== Tensor {self.data.shape} ===\ndata=\n{self.data}\ngrad=\n{self.grad}\n====================="

    def __add__(self, other: Tensor | float) -> Tensor:
        if not isinstance(other, Tensor):
            other = Tensor(other)

        out = Tensor(
            self.data + other.data,
            (self, other),
            "+",
        )

        def _backward() -> None:
            self.grad += unbroadcast(
                out.grad,
                self.data.shape,
            )
            other.grad += unbroadcast(
                out.grad,
                other.data.shape,
            )

        out._backward = _backward
        return out

    def __radd__(self, other: Tensor | float) -> Tensor:
        return self + other

    def __mul__(self, other: Tensor | float) -> Tensor:
        if not isinstance(other, Tensor):
            other = Tensor(other)

        out = Tensor(
            self.data * other.data,
            (self, other),
            "*",
        )

        def _backward() -> None:
            self.grad += unbroadcast(
                other.data * out.grad,
                self.data.shape,
            )
            other.grad += unbroadcast(
                self.data * out.grad,
                other.data.shape,
            )

        out._backward = _backward
        return out

    def __rmul__(self, other: Tensor | float) -> Tensor:
        return self * other

    def __neg__(self) -> Tensor:
        return self * -1.0

    def __sub__(self, other: Tensor | float) -> Tensor:
        return self + (-other)

    def __rsub__(self, other: Tensor | float) -> Tensor:
        return other + (-self)

    def __pow__(self, power: float) -> Tensor:
        out = Tensor(
            self.data**power,
            (self,),
            f"**{power}",
        )

        def _backward() -> None:
            self.grad += power * (self.data ** (power - 1)) * out.grad

        out._backward = _backward
        return out

    def __truediv__(self, other: Tensor | float) -> Tensor:
        if not isinstance(other, Tensor):
            other = Tensor(other)

        return self * (other**-1)

    def __rtruediv__(self, other: Tensor | float) -> Tensor:
        if not isinstance(other, Tensor):
            other = Tensor(other)

        return other * (self**-1)

    def __matmul__(self, other: Tensor) -> Tensor:
        out = Tensor(
            self.data @ other.data,
            (self, other),
            "@",
        )

        def _backward() -> None:
            da = out.grad @ np.swapaxes(other.data, -1, -2)
            db = np.swapaxes(self.data, -1, -2) @ out.grad

            self.grad += unbroadcast(
                da,
                self.data.shape,
            )
            other.grad += unbroadcast(
                db,
                other.data.shape,
            )

        out._backward = _backward
        return out

    def sum(
        self,
        axis: int | tuple[int, ...] | None = None,
        keepdims: bool = False,
    ) -> Tensor:
        out = Tensor(
            self.data.sum(
                axis=axis,
                keepdims=keepdims,
            ),
            (self,),
            "sum",
        )

        def _backward() -> None:
            grad = out.grad

            if axis is None:
                grad = np.broadcast_to(
                    grad,
                    self.data.shape,
                )
            else:
                axes = (axis,) if isinstance(axis, int) else tuple(axis)
                axes = tuple(a if a >= 0 else a + self.data.ndim for a in axes)

                if not keepdims:
                    for a in sorted(axes):
                        grad = np.expand_dims(
                            grad,
                            axis=a,
                        )

                grad = np.broadcast_to(
                    grad,
                    self.data.shape,
                )

            self.grad += grad

        out._backward = _backward
        return out

    def mean(
        self,
        axis: int | tuple[int, ...] | None = None,
        keepdims: bool = False,
    ) -> Tensor:
        if axis is None:
            n = self.data.size
        else:
            axes = (axis,) if isinstance(axis, int) else tuple(axis)
            n = int(np.prod([self.data.shape[a] for a in axes]))

        return self.sum(
            axis=axis,
            keepdims=keepdims,
        ) / float(n)

    def backward(self) -> None:
        topo: list[Tensor] = []
        visited: set[Tensor] = set()

        def build(v: Tensor) -> None:
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build(child)
                topo.append(v)

        build(self)

        self.grad = np.ones_like(
            self.data,
            dtype=np.float32,
        )

        for node in reversed(topo):
            node._backward()


class Parameter(Tensor):
    """
    学習するTensorであることを示す
    """
