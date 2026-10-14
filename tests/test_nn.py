from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from pico_gpt.nn import Module
from pico_gpt.tensor import Parameter, Tensor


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
