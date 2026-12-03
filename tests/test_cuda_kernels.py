"""The custom CUDA kernels must give the same results as the original NumPy/CuPy layers (skipped without a GPU)."""

import numpy as np
import pytest

from src.backend import BackendPolicy, backend
from src.cuda import FusedAdam, FusedBatchNormalization, FusedConv1D, FusedELU, FusedLeakyReLU
from src.layers import ELU, BatchNormalization, Dense, LeakyReLU
from src.optimizer import Adam


@pytest.fixture(autouse=True)
def gpu_backend():
    backend.configure(BackendPolicy(use_gpu=True, min_gpu_bytes=0), dataset_bytes=1)
    if backend.name != "cupy":
        backend.configure(BackendPolicy(use_gpu=False), dataset_bytes=0)
        pytest.skip("CuPy / CUDA runtime not available")
    yield
    backend.configure(BackendPolicy(use_gpu=False), dataset_bytes=0)


def _gpu(a):
    return backend.asarray(np.asarray(a, dtype=np.float32), dtype=backend.xp.float32)


def _cpu(a):
    return backend.to_numpy(a)


@pytest.mark.parametrize("shape", [(16, 8, 50), (64, 32, 1500), (32, 20)])
def test_fused_batchnorm_matches_original(shape):
    rng = np.random.default_rng(0)
    x = _gpu(rng.standard_normal(shape) * 3 + 1.5)
    dy = _gpu(rng.standard_normal(shape))
    original, fused = BatchNormalization(), FusedBatchNormalization()
    original(x)
    fused(x)  # build + one training step each, so the running stats differ from the initial ones
    fused.gamma, fused.beta = original.gamma.copy(), original.beta.copy()
    fused.running_mean, fused.running_var = original.running_mean.copy(), original.running_var.copy()

    y_o, y_f = original.forward(x, training=True), fused.forward(x, training=True)
    np.testing.assert_allclose(_cpu(y_f), _cpu(y_o), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(_cpu(fused.running_mean), _cpu(original.running_mean), rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(_cpu(fused.running_var), _cpu(original.running_var), rtol=1e-4, atol=1e-5)

    dx_o, dx_f = original.backward(dy), fused.backward(dy)
    np.testing.assert_allclose(_cpu(dx_f), _cpu(dx_o), rtol=1e-3, atol=1e-4)
    for g_f, g_o in zip(fused.gradients, original.gradients, strict=True):  # dgamma, dbeta
        np.testing.assert_allclose(_cpu(g_f), _cpu(g_o), rtol=1e-3, atol=1e-2)

    np.testing.assert_allclose(
        _cpu(fused.forward(x, training=False)), _cpu(original.forward(x, training=False)), rtol=1e-4, atol=1e-4
    )


@pytest.mark.parametrize(("original_cls", "fused_cls"), [(LeakyReLU, FusedLeakyReLU), (ELU, FusedELU)])
def test_fused_activations_match_original(original_cls, fused_cls):
    rng = np.random.default_rng(0)
    x, dy = _gpu(rng.standard_normal((8, 16, 100))), _gpu(rng.standard_normal((8, 16, 100)))
    original, fused = original_cls(), fused_cls()
    np.testing.assert_allclose(_cpu(fused(x)), _cpu(original(x)), rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(_cpu(fused.backward(dy)), _cpu(original.backward(dy)), rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize(("kernel_size", "stride", "padding"), [(31, 1, 15), (15, 2, 7), (7, 2, 3), (5, 2, 0)])
def test_col2im_kernel_matches_vectorised_reference(kernel_size, stride, padding):
    rng = np.random.default_rng(0)
    x = _gpu(rng.standard_normal((4, 6, 301)))
    cuda_layer = FusedConv1D(8, kernel_size, stride=stride, padding=padding, use_cuda_kernel=True)
    ref_layer = FusedConv1D(8, kernel_size, stride=stride, padding=padding, use_cuda_kernel=False)
    out = cuda_layer(x)
    ref_layer(x)
    ref_layer.kernel, ref_layer.bias = cuda_layer.kernel.copy(), cuda_layer.bias.copy()
    ref_layer.forward(x)
    dy = _gpu(rng.standard_normal(out.shape))
    np.testing.assert_allclose(_cpu(cuda_layer.backward(dy)), _cpu(ref_layer.backward(dy)), rtol=1e-4, atol=1e-4)


def test_fused_adam_matches_original():
    rng = np.random.default_rng(0)
    x = _gpu(rng.standard_normal((32, 20)))
    layers = []
    for _ in range(2):
        layer = Dense(10)
        layer(x)
        layers.append(layer)
    layers[1].kernel[...] = layers[0].kernel
    layers[1].bias[...] = layers[0].bias
    original, fused = Adam(learning_rate=1e-2), FusedAdam(learning_rate=1e-2)
    for step in range(5):
        grads = [_gpu(rng.standard_normal(w.shape)) for w in layers[0].trainable_weights]
        for layer in layers:
            layer.gradients = [g.copy() for g in grads]
        original.update([layers[0]])
        fused.update([layers[1]])
    for w_f, w_o in zip(layers[1].trainable_weights, layers[0].trainable_weights, strict=True):
        np.testing.assert_allclose(_cpu(w_f), _cpu(w_o), rtol=1e-5, atol=1e-6)
