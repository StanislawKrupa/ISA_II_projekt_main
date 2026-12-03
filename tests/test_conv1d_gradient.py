import numpy as np
import pytest

from src.backend import BackendPolicy, backend
from src.cuda import FusedConv1D
from src.layers import Conv1D

CONFIGS = [  # (kernel_size, stride, padding)
    (3, 1, 1),
    (3, 2, 1),
    (5, 2, 0),
    (3, 3, 0),  # stride == kernel_size -> windows do not overlap
    (31, 1, 15),  # conv1 of the HAR model
    (15, 2, 7),  # conv2
]


@pytest.fixture(autouse=True)
def numpy_backend():
    backend.configure(BackendPolicy(use_gpu=False), dataset_bytes=0)


def _layer_float64(cls, kernel_size, stride, padding, x):
    layer = cls(4, kernel_size, stride=stride, padding=padding)
    layer(x.astype(np.float32))  # build
    layer.kernel = layer.kernel.astype(np.float64)
    layer.bias = layer.bias.astype(np.float64)
    return layer


def _numerical_input_gradient(layer, x, upstream, eps=1e-6):
    num = np.zeros_like(x)
    for idx in np.ndindex(x.shape):
        x_plus, x_minus = x.copy(), x.copy()
        x_plus[idx] += eps
        x_minus[idx] -= eps
        f_plus = np.sum(layer.forward(x_plus, training=False) * upstream)
        f_minus = np.sum(layer.forward(x_minus, training=False) * upstream)
        num[idx] = (f_plus - f_minus) / (2 * eps)
    return num


def _analytic(layer, x, rng):
    out = layer.forward(x, training=True)
    upstream = rng.standard_normal(out.shape)
    return layer.backward(upstream), upstream


@pytest.mark.parametrize(("kernel_size", "stride", "padding"), CONFIGS)
def test_fused_conv1d_input_gradient_matches_numerical(kernel_size, stride, padding):
    rng = np.random.default_rng(0)
    x = rng.standard_normal((2, 3, 40))
    layer = _layer_float64(FusedConv1D, kernel_size, stride, padding, x)
    dx, upstream = _analytic(layer, x, rng)
    np.testing.assert_allclose(dx, _numerical_input_gradient(layer, x, upstream), rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize(("kernel_size", "stride", "padding"), CONFIGS)
def test_fused_conv1d_forward_and_weight_gradient_equal_original(kernel_size, stride, padding):
    if padding == 0:
        pytest.skip("the original Conv1D.forward crashes for padding=0")
    rng = np.random.default_rng(1)
    x = rng.standard_normal((2, 3, 40)).astype(np.float32)
    original = Conv1D(4, kernel_size, stride=stride, padding=padding)
    original(x)
    fused = FusedConv1D(4, kernel_size, stride=stride, padding=padding)
    fused(x)
    fused.kernel, fused.bias = original.kernel.copy(), original.bias.copy()

    out_o, out_f = original.forward(x), fused.forward(x)
    np.testing.assert_allclose(out_f, out_o, rtol=1e-6)
    upstream = rng.standard_normal(out_o.shape).astype(np.float32)
    original.backward(upstream)
    fused.backward(upstream)
    for g_f, g_o in zip(fused.gradients, original.gradients, strict=True):
        np.testing.assert_allclose(g_f, g_o, rtol=1e-5, atol=1e-6)


@pytest.mark.xfail(strict=True, reason="known bug of the original Conv1D, kept unchanged for comparability: "
                                       "overlapping windows lose their summed input gradient")
def test_original_conv1d_input_gradient_with_overlapping_windows():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((2, 3, 20))
    layer = _layer_float64(Conv1D, 3, 1, 1, x)
    dx, upstream = _analytic(layer, x, rng)
    np.testing.assert_allclose(dx, _numerical_input_gradient(layer, x, upstream), rtol=1e-5, atol=1e-7)
