from __future__ import annotations

from collections.abc import Callable
from types import EllipsisType
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

type IndexKey = int | slice | EllipsisType | np.ndarray
type TensorIndex = IndexKey | tuple[IndexKey, ...]
type Constant = float | np.ndarray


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
    微分可能な原始的な演算をTensorに置く。それらの組み合わせ（Softmaxなど）は`pico_gpt.functional`に。\n
    """

    data: np.ndarray
    grad: np.ndarray
    _prev: tuple[Tensor, ...]
    # 出力の勾配は引数で受け取る。クロージャがoutを参照すると循環参照になり、計算グラフがGCまで解放されずメモリが膨らむ
    _backward: Callable[[np.ndarray], None]

    # ndarray + Tensor でnumpyがTensorを要素とするobject配列を作らず、Tensor.__radd__などに処理を譲るようにする
    __array_ufunc__ = None

    def __init__(
        self,
        data: ArrayLike,
        _children: tuple[Tensor, ...] = (),
    ) -> None:
        self.data = np.asarray(data, dtype=np.float32)
        self.grad = np.zeros_like(self.data, dtype=np.float32)

        self._prev = _children
        self._backward = lambda grad: None

    @property
    def shape(self) -> tuple[int, ...]:
        return self.data.shape

    @property
    def ndim(self) -> int:
        return self.data.ndim

    @property
    def mT(self) -> Tensor:
        "2次元以上のTensorにおいて最後の2軸を入れ替える（転置）"
        return self.swapaxes(-1, -2)

    def __repr__(self) -> str:
        return f"=== Tensor {self.data.shape} ===\ndata=\n{self.data}\ngrad=\n{self.grad}\n====================="

    def __add__(self, other: Tensor | Constant) -> Tensor:
        if isinstance(other, Tensor):
            out = Tensor(self.data + other.data, (self, other))
        else:
            out = Tensor(self.data + np.asarray(other, dtype=np.float32), (self,))

        def _backward(grad: np.ndarray) -> None:
            self.grad += unbroadcast(grad, self.data.shape)
            if isinstance(other, Tensor):
                other.grad += unbroadcast(grad, other.data.shape)

        out._backward = _backward
        return out

    def __radd__(self, other: Constant) -> Tensor:
        return self + other

    def __mul__(self, other: Tensor | Constant) -> Tensor:
        if isinstance(other, Tensor):
            other_data = other.data
            out = Tensor(self.data * other_data, (self, other))
        else:
            other_data = np.asarray(other, dtype=np.float32)
            out = Tensor(self.data * other_data, (self,))

        def _backward(grad: np.ndarray) -> None:
            self.grad += unbroadcast(other_data * grad, self.data.shape)
            if isinstance(other, Tensor):
                other.grad += unbroadcast(self.data * grad, other.data.shape)

        out._backward = _backward
        return out

    def __rmul__(self, other: Constant) -> Tensor:
        return self * other

    def __neg__(self) -> Tensor:
        return self * -1.0

    def __sub__(self, other: Tensor | Constant) -> Tensor:
        return self + (-other)

    def __rsub__(self, other: Constant) -> Tensor:
        return -self + other

    def __pow__(self, power: float) -> Tensor:
        out = Tensor(
            self.data**power,
            (self,),
        )

        def _backward(grad: np.ndarray) -> None:
            self.grad += power * (self.data ** (power - 1)) * grad

        out._backward = _backward
        return out

    def __truediv__(self, other: Tensor | Constant) -> Tensor:
        if isinstance(other, Tensor):
            return self * other**-1
        return self * (1.0 / np.asarray(other, dtype=np.float32))

    def __rtruediv__(self, other: Constant) -> Tensor:
        return self**-1 * other

    def __matmul__(self, other: Tensor) -> Tensor:
        out = Tensor(
            self.data @ other.data,
            (self, other),
        )

        def _backward(grad: np.ndarray) -> None:
            da = grad @ np.swapaxes(other.data, -1, -2)
            db = np.swapaxes(self.data, -1, -2) @ grad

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

        def _backward(grad: np.ndarray) -> None:
            # NumPyの型スタブがsliceやEllipsisに未対応だがランタイムでは正常動作するため
            np.add.at(self.grad, key, grad)  # pyright: ignore[reportArgumentType]

        out._backward = _backward
        return out

    def reshape(self, *shape: int | tuple[int, ...] | list[int]) -> Tensor:
        target_shape = self._normalize_shape(shape)
        out = Tensor(
            self.data.reshape(target_shape),
            (self,),
        )

        def _backward(grad: np.ndarray) -> None:
            self.grad += grad.reshape(self.data.shape)

        out._backward = _backward
        return out

    @staticmethod
    def _normalize_shape(shape: tuple[Any, ...]) -> tuple[int, ...]:
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            return tuple(int(s) for s in shape[0])
        return tuple(int(s) for s in shape)

    def swapaxes(self, axis1: int, axis2: int) -> Tensor:
        out = Tensor(
            np.swapaxes(self.data, axis1, axis2),
            (self,),
        )

        def _backward(grad: np.ndarray) -> None:
            self.grad += np.swapaxes(grad, axis1, axis2)

        out._backward = _backward
        return out

    @staticmethod
    def concatenate(tensors: list[Tensor], axis: int = 0) -> Tensor:
        out = Tensor(np.concatenate([t.data for t in tensors], axis=axis), tuple(tensors))
        boundaries = np.cumsum([t.shape[axis] for t in tensors[:-1]])

        def _backward(grad: np.ndarray) -> None:
            for t, t_grad in zip(tensors, np.split(grad, boundaries, axis=axis), strict=True):
                t.grad += t_grad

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

        def _backward(grad: np.ndarray) -> None:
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
        exp = np.exp(self.data)
        out = Tensor(exp, (self,))

        def _backward(grad: np.ndarray) -> None:
            self.grad += exp * grad

        out._backward = _backward
        return out

    def log(self) -> Tensor:
        out = Tensor(
            np.log(self.data),
            (self,),
        )

        def _backward(grad: np.ndarray) -> None:
            self.grad += (1.0 / self.data) * grad

        out._backward = _backward
        return out

    def sqrt(self) -> Tensor:
        sqrt = np.sqrt(self.data)
        out = Tensor(sqrt, (self,))

        def _backward(grad: np.ndarray) -> None:
            self.grad += (0.5 / sqrt) * grad

        out._backward = _backward
        return out

    def relu(self) -> Tensor:
        out = Tensor(
            np.maximum(0, self.data),
            (self,),
        )

        def _backward(grad: np.ndarray) -> None:
            self.grad += (self.data > 0) * grad

        out._backward = _backward
        return out

    def _build_topo(self, visited: set[Tensor], topo: list[Tensor]) -> None:
        if self not in visited:
            visited.add(self)
            for child in self._prev:
                child._build_topo(visited, topo)
            topo.append(self)

    def backward(self) -> None:
        topo: list[Tensor] = []
        self._build_topo(set(), topo)

        self.grad = np.ones_like(
            self.data,
            dtype=np.float32,
        )

        for node in reversed(topo):
            node._backward(node.grad)


class Parameter(Tensor):
    """学習するTensorであることを示す"""
