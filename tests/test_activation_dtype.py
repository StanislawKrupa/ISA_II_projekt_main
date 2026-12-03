import numpy as np
import pytest

from src.layers.activation import ELU, LeakyReLU, ReLU, Sigmoid, Softmax, Tanh


@pytest.mark.parametrize("layer_cls", [ReLU, LeakyReLU, ELU, Sigmoid, Tanh, Softmax])
def test_float32_is_preserved_in_forward_and_backward(layer_cls):
    """Activations must not promote float32 tensors to float64 (slower on GPU, breaks `out=` buffers in Dense)."""
    layer = layer_cls()
    x = np.random.randn(4, 6).astype(np.float32)
    out = layer(x)
    grad = layer.backward(np.random.randn(*out.shape).astype(np.float32))
    assert out.dtype == np.float32
    assert grad.dtype == np.float32


def test_softmax_backward_matches_numerical_gradient_for_weighted_loss():
    """d/dx sum(w * softmax(x)) - a non-trivial upstream gradient (the gradient of sum(softmax) is always 0)."""
    rng = np.random.default_rng(0)
    x = rng.standard_normal((3, 5))
    w = rng.standard_normal((3, 5))
    eps = 1e-6

    numerical = np.zeros_like(x)
    for i in range(x.shape[0]):
        for j in range(x.shape[1]):
            x_plus, x_minus = x.copy(), x.copy()
            x_plus[i, j] += eps
            x_minus[i, j] -= eps
            numerical[i, j] = (np.sum(w * Softmax()(x_plus)) - np.sum(w * Softmax()(x_minus))) / (2 * eps)

    softmax = Softmax()
    softmax(x)
    np.testing.assert_allclose(softmax.backward(w), numerical, rtol=1e-5, atol=1e-8)


def test_leaky_relu_backward_values():
    layer = LeakyReLU(alpha=0.1)
    x = np.array([[-2.0, -0.5, 0.5, 2.0]], dtype=np.float32)
    layer(x)
    grad = layer.backward(np.ones_like(x))
    np.testing.assert_allclose(grad, [[0.1, 0.1, 1.0, 1.0]], rtol=1e-6)
