from __future__ import annotations

import numpy as np
import pytest
import torch

from lib.tensor import Tensor, unbroadcast


class TestTensorBasics:
    def test_initialization_casts_to_float32(self) -> None:
        t = Tensor([1, 2, 3])
        assert t.data.dtype == np.float32
        assert t.grad.dtype == np.float32

    def test_shape_and_ndim_properties(self) -> None:
        t = Tensor(np.zeros((2, 3, 4)))
        assert t.shape == (2, 3, 4)
        assert t.ndim == 3

    def test_transpose_property_T(self) -> None:
        t = Tensor([[1, 2, 3], [4, 5, 6]])
        assert t.T.shape == (3, 2)
        assert np.array_equal(t.T.data, np.array([[1, 4], [2, 5], [3, 6]], dtype=np.float32))


class TestArithmeticOperations:
    def test_addition_forward_and_backward(self) -> None:
        a = Tensor([1.0, 2.0])
        b = Tensor([3.0, 4.0])
        c = a + b
        assert np.array_equal(c.data, np.array([4.0, 6.0], dtype=np.float32))

        c.sum().backward()
        assert np.array_equal(a.grad, np.array([1.0, 1.0], dtype=np.float32))
        assert np.array_equal(b.grad, np.array([1.0, 1.0], dtype=np.float32))

    def test_scalar_addition(self) -> None:
        a = Tensor([1.0, 2.0])
        (a + 5.0).sum().backward()
        assert np.array_equal(a.grad, np.array([1.0, 1.0], dtype=np.float32))

    def test_scalar_right_addition(self) -> None:
        a = Tensor([1.0, 2.0])
        (5.0 + a).sum().backward()
        assert np.array_equal(a.grad, np.array([1.0, 1.0], dtype=np.float32))

    def test_subtraction_forward_and_backward(self) -> None:
        a = Tensor([5.0, 7.0])
        b = Tensor([2.0, 3.0])
        c = a - b
        assert np.array_equal(c.data, np.array([3.0, 4.0], dtype=np.float32))

        c.sum().backward()
        assert np.array_equal(a.grad, np.array([1.0, 1.0], dtype=np.float32))
        assert np.array_equal(b.grad, np.array([-1.0, -1.0], dtype=np.float32))

    def test_scalar_subtraction(self) -> None:
        a = Tensor([5.0, 7.0])
        (a - 2.0).sum().backward()
        assert np.array_equal(a.grad, np.array([1.0, 1.0], dtype=np.float32))

    def test_scalar_right_subtraction(self) -> None:
        a = Tensor([5.0, 7.0])
        (10.0 - a).sum().backward()
        assert np.array_equal(a.grad, np.array([-1.0, -1.0], dtype=np.float32))

    def test_multiplication_forward_and_backward(self) -> None:
        a = Tensor([2.0, 3.0])
        b = Tensor([4.0, 5.0])
        c = a * b
        assert np.array_equal(c.data, np.array([8.0, 15.0], dtype=np.float32))

        c.sum().backward()
        assert np.array_equal(a.grad, np.array([4.0, 5.0], dtype=np.float32))
        assert np.array_equal(b.grad, np.array([2.0, 3.0], dtype=np.float32))

    def test_scalar_multiplication(self) -> None:
        a = Tensor([2.0, 3.0])
        (a * 4.0).sum().backward()
        assert np.array_equal(a.grad, np.array([4.0, 4.0], dtype=np.float32))

    def test_scalar_right_multiplication(self) -> None:
        a = Tensor([2.0, 3.0])
        (4.0 * a).sum().backward()
        assert np.array_equal(a.grad, np.array([4.0, 4.0], dtype=np.float32))

    def test_division_forward_and_backward(self) -> None:
        a = Tensor([6.0, 8.0])
        b = Tensor([2.0, 4.0])
        c = a / b
        assert np.array_equal(c.data, np.array([3.0, 2.0], dtype=np.float32))

        c.sum().backward()
        assert np.array_equal(a.grad, np.array([0.5, 0.25], dtype=np.float32))
        assert np.array_equal(b.grad, np.array([-1.5, -0.5], dtype=np.float32))

    def test_scalar_right_division(self) -> None:
        a = Tensor([2.0, 4.0])
        c = 8.0 / a
        assert np.array_equal(c.data, np.array([4.0, 2.0], dtype=np.float32))

        c.sum().backward()
        assert np.array_equal(a.grad, np.array([-2.0, -0.5], dtype=np.float32))

    def test_power(self) -> None:
        a = Tensor([2.0, 3.0])
        c = a**3.0
        assert np.array_equal(c.data, np.array([8.0, 27.0], dtype=np.float32))

        c.sum().backward()
        assert np.array_equal(a.grad, np.array([12.0, 27.0], dtype=np.float32))

    def test_negation(self) -> None:
        a = Tensor([2.0, -3.0])
        c = -a
        assert np.array_equal(c.data, np.array([-2.0, 3.0], dtype=np.float32))

        c.sum().backward()
        assert np.array_equal(a.grad, np.array([-1.0, -1.0], dtype=np.float32))


class TestBroadcasting:
    def test_unbroadcast_higher_rank(self) -> None:
        grad_3d = np.ones((2, 3, 4), dtype=np.float32)
        result = unbroadcast(grad_3d, (3, 4))
        assert result.shape == (3, 4)
        assert np.array_equal(result, np.full((3, 4), 2.0, dtype=np.float32))

    def test_unbroadcast_singleton_axis(self) -> None:
        grad_2d = np.ones((3, 4), dtype=np.float32)
        result = unbroadcast(grad_2d, (1, 4))
        assert result.shape == (1, 4)
        assert np.array_equal(result, np.full((1, 4), 3.0, dtype=np.float32))

    def test_vector_matrix_broadcast_backward(self) -> None:
        matrix = Tensor([[1.0, 2.0], [3.0, 4.0]])
        vector = Tensor([10.0, 20.0])
        (matrix + vector).sum().backward()

        assert np.array_equal(matrix.grad, np.ones((2, 2), dtype=np.float32))
        assert np.array_equal(vector.grad, np.array([2.0, 2.0], dtype=np.float32))

    def test_outer_product_broadcast_backward(self) -> None:
        col = Tensor([[1.0], [2.0]])
        row = Tensor([[10.0, 20.0, 30.0]])
        (col * row).sum().backward()

        assert np.array_equal(col.grad, np.array([[60.0], [60.0]], dtype=np.float32))
        assert np.array_equal(row.grad, np.array([[3.0, 3.0, 3.0]], dtype=np.float32))


class TestMatmul:
    def test_matmul_2d(self) -> None:
        a_data = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
        b_data = np.array([[5.0, 6.0], [7.0, 8.0]], dtype=np.float32)

        a = Tensor(a_data)
        b = Tensor(b_data)
        (a @ b).sum().backward()

        a_torch = torch.tensor(a_data, requires_grad=True)
        b_torch = torch.tensor(b_data, requires_grad=True)
        (a_torch @ b_torch).sum().backward()

        assert a_torch.grad is not None and b_torch.grad is not None
        np.testing.assert_allclose(a.grad, a_torch.grad.numpy())
        np.testing.assert_allclose(b.grad, b_torch.grad.numpy())

    def test_matmul_batched_4d(self) -> None:
        rng = np.random.default_rng(123)
        a_data = rng.normal(size=(2, 4, 8, 16)).astype(np.float32)
        b_data = rng.normal(size=(2, 4, 16, 8)).astype(np.float32)

        a = Tensor(a_data)
        b = Tensor(b_data)
        out = a @ b
        loss = (out**2).sum()
        loss.backward()

        a_torch = torch.tensor(a_data, requires_grad=True)
        b_torch = torch.tensor(b_data, requires_grad=True)
        out_torch = a_torch @ b_torch
        (out_torch**2).sum().backward()

        assert a_torch.grad is not None and b_torch.grad is not None
        np.testing.assert_allclose(out.data, out_torch.detach().numpy(), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(a.grad, a_torch.grad.numpy(), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(b.grad, b_torch.grad.numpy(), rtol=1e-5, atol=1e-5)


class TestShapeOperations:
    def test_reshape_infer_dimension(self) -> None:
        data = np.arange(12, dtype=np.float32)
        x = Tensor(data)
        out = x.reshape(3, -1)
        assert out.shape == (3, 4)

        (out * 2.0).sum().backward()
        assert np.array_equal(x.grad, np.full(12, 2.0, dtype=np.float32))

    def test_transpose_default_inverts_all_axes(self) -> None:
        data = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
        x = Tensor(data)
        out = x.transpose()
        assert out.shape == (4, 3, 2)

        out.sum().backward()
        assert np.array_equal(x.grad, np.ones((2, 3, 4), dtype=np.float32))

    def test_transpose_custom_axes(self) -> None:
        data = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
        x = Tensor(data)
        out = x.transpose(2, 0, 1)
        assert out.shape == (4, 2, 3)

        weights = np.arange(24, dtype=np.float32).reshape(4, 2, 3)
        (out * Tensor(weights)).sum().backward()
        assert np.array_equal(x.grad, np.transpose(weights, (1, 2, 0)))

    def test_transpose_negative_axes(self) -> None:
        data = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
        x = Tensor(data)
        out = x.transpose(0, -1, -2)
        assert out.shape == (2, 4, 3)

        weights = np.arange(24, dtype=np.float32).reshape(2, 4, 3)
        (out * Tensor(weights)).sum().backward()

        expected_grad = np.transpose(weights, (0, 2, 1))
        assert np.array_equal(x.grad, expected_grad)

    def test_swapaxes_is_symmetric(self) -> None:
        data = np.arange(6, dtype=np.float32).reshape(2, 3)
        x = Tensor(data)
        out = x.swapaxes(0, 1)
        assert out.shape == (3, 2)
        assert np.array_equal(out.data, data.T)

        weights = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32)
        (out * Tensor(weights)).sum().backward()
        assert np.array_equal(x.grad, weights.T)

    def test_swapaxes_negative_axes(self) -> None:
        data = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
        x = Tensor(data)
        out = x.swapaxes(-1, -2)
        assert out.shape == (2, 4, 3)

        weights = np.arange(24, dtype=np.float32).reshape(2, 4, 3)
        (out * Tensor(weights)).sum().backward()

        expected_grad = np.swapaxes(weights, -1, -2)
        assert np.array_equal(x.grad, expected_grad)


class TestIndexing:
    def test_getitem_slice(self) -> None:
        data = np.arange(10, dtype=np.float32)
        x = Tensor(data)
        out = x[2:6]
        assert np.array_equal(out.data, np.array([2, 3, 4, 5], dtype=np.float32))

        out.sum().backward()
        expected_grad = np.zeros(10, dtype=np.float32)
        expected_grad[2:6] = 1.0
        assert np.array_equal(x.grad, expected_grad)

    def test_getitem_multidimensional_and_ellipsis(self) -> None:
        data = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
        x = Tensor(data)
        out = x[..., 1:3]
        assert out.shape == (2, 3, 2)

        out.sum().backward()
        expected_grad = np.zeros_like(data)
        expected_grad[..., 1:3] = 1.0
        assert np.array_equal(x.grad, expected_grad)

    def test_getitem_integer_array_indices(self) -> None:
        data = np.arange(12, dtype=np.float32).reshape(4, 3)
        x = Tensor(data)
        idx = np.array([1, 3])
        out = x[idx]
        assert np.array_equal(out.data, data[[1, 3]])

        out.sum().backward()
        expected_grad = np.zeros_like(data)
        expected_grad[[1, 3]] = 1.0
        assert np.array_equal(x.grad, expected_grad)

    def test_getitem_tensor_index_raises_type_error(self) -> None:
        x = Tensor([1.0, 2.0, 3.0])
        idx = Tensor([0, 1])
        with pytest.raises(TypeError, match="Tensor indices must be integer np.ndarray, not Tensor"):
            _ = x[idx]  # type: ignore[index]

    def test_getitem_duplicate_indices_accumulates_gradients(self) -> None:
        data = np.arange(12, dtype=np.float32).reshape(4, 3)
        x = Tensor(data)
        idx = np.array([1, 1, 2])
        out = x[idx]
        out.sum().backward()

        expected_grad = np.zeros_like(data)
        expected_grad[1] = 2.0
        expected_grad[2] = 1.0
        assert np.array_equal(x.grad, expected_grad)


class TestActivationsAndMath:
    def test_relu_forward_and_backward(self) -> None:
        x = Tensor([-2.0, 0.0, 3.0])
        out = x.relu()
        assert np.array_equal(out.data, np.array([0.0, 0.0, 3.0], dtype=np.float32))

        out.sum().backward()
        assert np.array_equal(x.grad, np.array([0.0, 0.0, 1.0], dtype=np.float32))

    def test_exp_and_log(self) -> None:
        x_data = np.array([0.5, 1.5, 3.0], dtype=np.float32)
        x = Tensor(x_data)
        out = x.exp().log()
        np.testing.assert_allclose(out.data, x_data, rtol=1e-6)

        out.sum().backward()
        np.testing.assert_allclose(x.grad, np.ones_like(x_data), rtol=1e-6)

    def test_sqrt(self) -> None:
        x = Tensor([1.0, 4.0, 9.0])
        out = x.sqrt()
        assert np.array_equal(out.data, np.array([1.0, 2.0, 3.0], dtype=np.float32))

        out.sum().backward()
        np.testing.assert_allclose(x.grad, [0.5, 0.25, 1.0 / 6.0], rtol=1e-6)


class TestReductions:
    def test_sum_all(self) -> None:
        x = Tensor([[1.0, 2.0], [3.0, 4.0]])
        total = x.sum()
        assert total.data == 10.0

        (total * 3.0).backward()
        assert np.array_equal(x.grad, np.full((2, 2), 3.0, dtype=np.float32))

    @pytest.mark.parametrize("keepdims", [False, True])
    def test_sum_axis(self, keepdims: bool) -> None:
        x = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        out = x.sum(axis=0, keepdims=keepdims)
        assert out.shape == ((1, 3) if keepdims else (3,))
        assert np.array_equal(out.data.reshape(3), np.array([5.0, 7.0, 9.0], dtype=np.float32))

        weights = Tensor(np.full(out.shape, 2.0, dtype=np.float32))
        (out * weights).sum().backward()
        assert np.array_equal(x.grad, np.full((2, 3), 2.0, dtype=np.float32))

    def test_mean_all(self) -> None:
        x = Tensor([[1.0, 2.0], [3.0, 4.0]])
        avg = x.mean()
        assert avg.data == 2.5

        avg.backward()
        assert np.array_equal(x.grad, np.full((2, 2), 0.25, dtype=np.float32))

    @pytest.mark.parametrize("keepdims", [False, True])
    def test_mean_axis(self, keepdims: bool) -> None:
        x = Tensor([[1.0, 3.0], [5.0, 7.0]])
        out = x.mean(axis=1, keepdims=keepdims)
        assert out.shape == ((2, 1) if keepdims else (2,))
        assert np.array_equal(out.data.reshape(2), np.array([2.0, 6.0], dtype=np.float32))

        out.sum().backward()
        assert np.array_equal(x.grad, np.full((2, 2), 0.5, dtype=np.float32))


class TestAutogradGraph:
    def test_diamond_graph_gradient_accumulation(self) -> None:
        x = Tensor([3.0])
        y = x + x
        z = y * y
        z.backward()
        assert z.data == 36.0
        assert x.grad == 24.0

    def test_residual_connection_gradient_flow(self) -> None:
        x = Tensor([2.0])
        y = x + (x**2.0)
        y.backward()
        assert y.data == 6.0
        assert x.grad == 5.0


@pytest.mark.parametrize("axis", [0, -1, -2])
def test_concatenate_forward_backward_with_shared_tensor(axis: int) -> None:
    rng = np.random.default_rng(0)
    a = Tensor(rng.normal(size=(2, 3)))
    b = Tensor(rng.normal(size=(2, 3)))
    out = Tensor.concatenate([a, b, a], axis=axis)
    weights = rng.normal(size=out.shape).astype(np.float32)
    (out * Tensor(weights)).sum().backward()
    a_t = torch.tensor(a.data, requires_grad=True)
    b_t = torch.tensor(b.data, requires_grad=True)
    out_t = torch.cat([a_t, b_t, a_t], dim=axis)
    (out_t * torch.tensor(weights)).sum().backward()
    assert a_t.grad is not None and b_t.grad is not None
    np.testing.assert_allclose(out.data, out_t.detach().numpy(), atol=1e-6)
    np.testing.assert_allclose(a.grad, a_t.grad.numpy(), atol=1e-6)
    np.testing.assert_allclose(b.grad, b_t.grad.numpy(), atol=1e-6)
