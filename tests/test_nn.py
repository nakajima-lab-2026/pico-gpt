from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from lib.nn import Module
from lib.tensor import Parameter, Tensor


def test_module_is_abstract() -> None:
    class IncompleteModule(Module):
        pass

    with pytest.raises(TypeError):
        IncompleteModule()  # type: ignore[abstract]


def test_parameters_weight_tying() -> None:
    class Model(Module):
        def __init__(self) -> None:
            shared = Parameter(np.zeros((2, 2)))
            self.p1 = shared
            self.p2 = shared
            self.p3 = Parameter(np.ones(2))

        def forward(self, x: Tensor) -> Tensor:
            return x

    model = Model()
    params = model.parameters()
    assert len(params) == 2
    assert id(params[0]) != id(params[1])


def test_parameters_shared_or_circular_module() -> None:
    class SubModule(Module):
        parent: Any

        def __init__(self) -> None:
            self.weight = Parameter(np.ones((2, 2)))
            self.parent = None

        def forward(self, x: Tensor) -> Tensor:
            return x

    class Model(Module):
        circular_sub: SubModule

        def __init__(self) -> None:
            sub = SubModule()
            self.sub1 = sub
            self.sub2 = sub
            self.sub_list = [sub]
            self.sub_dict = {"sub": sub}

        def forward(self, x: Tensor) -> Tensor:
            return x

    model = Model()
    params = model.parameters()
    assert len(params) == 1

    sub_circ = SubModule()
    sub_circ.parent = model
    model.circular_sub = sub_circ
    params_circ = model.parameters()
    assert len(params_circ) == 2


@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("biased", [False, True])
def test_column_linear_value_and_grads(batched: bool, biased: bool) -> None:
    import torch

    from lib.nn import ColumnLinear, NonBiasedLinear

    rng = np.random.default_rng(0)
    m = ColumnLinear(3, 5, rng) if biased else NonBiasedLinear(3, 5, rng)
    assert m.weight.shape == (5, 3)
    x = Tensor(rng.normal(size=(2, 3, 4) if batched else (3, 4)))
    if isinstance(m, ColumnLinear):
        m.bias.data = rng.normal(size=5).astype(np.float32)
    out = m.forward(x)
    weights = rng.normal(size=out.shape).astype(np.float32)
    (out * Tensor(weights)).sum().backward()
    x_t = torch.tensor(x.data.swapaxes(-1, -2), requires_grad=True)
    w_t = torch.tensor(m.weight.data, requires_grad=True)
    b_t = torch.tensor(m.bias.data, requires_grad=True) if isinstance(m, ColumnLinear) else None
    out_t = torch.nn.functional.linear(x_t, w_t, b_t)
    (out_t * torch.tensor(weights.swapaxes(-1, -2))).sum().backward()
    np.testing.assert_allclose(out.data, out_t.detach().numpy().swapaxes(-1, -2), atol=1e-6)
    assert x_t.grad is not None and w_t.grad is not None
    np.testing.assert_allclose(x.grad, x_t.grad.numpy().swapaxes(-1, -2), atol=1e-6)
    np.testing.assert_allclose(m.weight.grad, w_t.grad.numpy(), atol=1e-6)
    if isinstance(m, ColumnLinear):
        assert b_t is not None and b_t.grad is not None
        np.testing.assert_allclose(m.bias.grad, b_t.grad.numpy(), atol=1e-6)
    else:
        assert not hasattr(m, "bias") and len(m.parameters()) == 1
