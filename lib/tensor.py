from __future__ import annotations

from collections.abc import Callable
from types import EllipsisType
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

type IndexKey = int | slice | EllipsisType | np.ndarray
type TensorIndex = IndexKey | tuple[IndexKey, ...]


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
    """
    微分可能な原始的な演算をTensorに置く。それらの組み合わせ（Softmaxなど）は`lib.functional`に。\n
    """

    data: np.ndarray
    grad: np.ndarray
    _prev: set[Tensor]
    _backward: Callable[[], None]

    def __init__(
        self,
        data: ArrayLike,
        _children: tuple[Tensor, ...] = (),
    ) -> None:
        self.data = np.asarray(data, dtype=np.float32)
        self.grad = np.zeros_like(self.data, dtype=np.float32)

        self._prev = set(_children)
        self._backward = lambda: None

    @property
    def shape(self) -> tuple[int, ...]:
        return self.data.shape

    @property
    def ndim(self) -> int:
        return self.data.ndim

    @property
    def T(self) -> Tensor:
        return self.transpose()

    def __repr__(self) -> str:
        return f"=== Tensor {self.data.shape} ===\ndata=\n{self.data}\ngrad=\n{self.grad}\n====================="

    def __add__(self, other: Tensor | float) -> Tensor:
        if not isinstance(other, Tensor):
            other = Tensor(other)

        out = Tensor(
            self.data + other.data,
            (self, other),
        )

        def _backward() -> None:
            self.grad += unbroadcast(out.grad, self.data.shape)
            other.grad += unbroadcast(out.grad, other.data.shape)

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
        )

        def _backward() -> None:
            self.grad += unbroadcast(other.data * out.grad, self.data.shape)
            other.grad += unbroadcast(self.data * out.grad, other.data.shape)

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
        )

        def _backward() -> None:
            da = out.grad @ np.swapaxes(other.data, -1, -2)
            db = np.swapaxes(self.data, -1, -2) @ out.grad

            self.grad += unbroadcast(da, self.data.shape)
            other.grad += unbroadcast(db, other.data.shape)

        out._backward = _backward
        return out

    def __getitem__(self, key: TensorIndex) -> Tensor:
        if isinstance(key, Tensor):
            raise TypeError("Tensor indices must be integer np.ndarray, not Tensor.")

        out = Tensor(
            self.data[key],
            (self,),
        )

        def _backward() -> None:
            # NumPyの型スタブがsliceやEllipsisに未対応だがランタイムでは正常動作するため
            np.add.at(self.grad, key, out.grad)  # pyright: ignore[reportArgumentType]

        out._backward = _backward
        return out

    def reshape(self, *shape: int | tuple[int, ...] | list[int]) -> Tensor:
        target_shape = self._normalize_shape(shape)
        out = Tensor(
            self.data.reshape(target_shape),
            (self,),
        )

        def _backward() -> None:
            self.grad += out.grad.reshape(self.data.shape)

        out._backward = _backward
        return out

    @staticmethod
    def _normalize_shape(shape: tuple[Any, ...]) -> tuple[int, ...]:
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            return tuple(int(s) for s in shape[0])
        return tuple(int(s) for s in shape)

    @staticmethod
    def _normalize_axes(axes: tuple[Any, ...], ndim: int) -> tuple[int, ...]:
        if not axes:
            raw_axes = tuple(reversed(range(ndim)))
        elif len(axes) == 1 and isinstance(axes[0], (tuple, list)):
            raw_axes = tuple(int(a) for a in axes[0])
        else:
            raw_axes = tuple(int(a) for a in axes)

        return tuple(a % ndim for a in raw_axes)

    def transpose(self, *axes: int | tuple[int, ...] | list[int]) -> Tensor:
        target_axes = self._normalize_axes(axes, self.data.ndim)
        inv_axes = tuple(int(i) for i in np.argsort(target_axes))
        out = Tensor(
            np.transpose(self.data, target_axes),
            (self,),
        )

        def _backward() -> None:
            self.grad += np.transpose(out.grad, inv_axes)

        out._backward = _backward
        return out

    def swapaxes(self, axis1: int, axis2: int) -> Tensor:
        out = Tensor(
            np.swapaxes(self.data, axis1, axis2),
            (self,),
        )

        def _backward() -> None:
            self.grad += np.swapaxes(out.grad, axis1, axis2)

        out._backward = _backward
        return out

    @staticmethod
    def concatenate(tensors: list[Tensor], axis: int = 0) -> Tensor:
        """ヘッドの列ベクトルを縦に連結する。逆伝播では勾配を元の各ヘッドへ分配する。"""
        out = Tensor(np.concatenate([t.data for t in tensors], axis=axis), tuple(tensors))
        boundaries = np.cumsum([t.shape[axis] for t in tensors[:-1]])

        def _backward() -> None:
            for t, grad in zip(tensors, np.split(out.grad, boundaries, axis=axis), strict=True):
                t.grad += grad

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
        )

        def _backward() -> None:
            grad = out.grad

            if axis is None:
                grad = np.broadcast_to(grad, self.data.shape)
            else:
                axes = (axis,) if isinstance(axis, int) else tuple(axis)
                axes = tuple(a if a >= 0 else a + self.data.ndim for a in axes)

                if not keepdims:
                    for a in sorted(axes):
                        grad = np.expand_dims(grad, axis=a)

                grad = np.broadcast_to(grad, self.data.shape)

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

    def exp(self) -> Tensor:
        out = Tensor(
            np.exp(self.data),
            (self,),
        )

        def _backward() -> None:
            self.grad += out.data * out.grad

        out._backward = _backward
        return out

    def log(self) -> Tensor:
        out = Tensor(
            np.log(self.data),
            (self,),
        )

        def _backward() -> None:
            self.grad += (1.0 / self.data) * out.grad

        out._backward = _backward
        return out

    def sqrt(self) -> Tensor:
        out = Tensor(
            np.sqrt(self.data),
            (self,),
        )

        def _backward() -> None:
            self.grad += (0.5 / out.data) * out.grad

        out._backward = _backward
        return out

    def relu(self) -> Tensor:
        out = Tensor(
            np.maximum(0, self.data),
            (self,),
        )

        def _backward() -> None:
            self.grad += (self.data > 0) * out.grad

        out._backward = _backward
        return out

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
    """学習するTensorであることを示す"""
