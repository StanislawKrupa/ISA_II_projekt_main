"""Drop-in replacements of the original layers / optimizer that use the custom CUDA kernels from kernels.py.

Each class inherits from the original one and keeps its parameters, so a model built from these classes trains
with exactly the same maths. The original classes are left untouched - both versions can be benchmarked and
compared side by side. On the NumPy backend (or for non-float32 data) every class falls back to the original code,
except FusedConv1D.backward, which always computes the correct input gradient (see below).
"""

import math

from src.backend import backend
from src.layers.activation.elu import ELU
from src.layers.activation.leaky_relu import LeakyReLU
from src.layers.batch_normalization import BatchNormalization
from src.layers.conv1d import Conv1D
from src.optimizer.adam import Adam
from src.types import Array

from . import kernels


def kernels_enabled(*arrays) -> bool:
    """Custom kernels run only on the CuPy backend and for float32 tensors."""
    return backend.name == "cupy" and all(a.dtype == backend.xp.float32 for a in arrays)


class FusedConv1D(Conv1D):
    """Conv1D with a correct input gradient.

    The original Conv1D.backward accumulates the gradient with `dx_windows += ...` on an `as_strided` view whose
    windows overlap (stride < kernel_size). For such views NumPy / CuPy do NOT sum the overlapping contributions -
    every element keeps only the last one written - so the gradient passed to the previous layers is wrong
    (the weight gradient is correct). Here the overlap is resolved explicitly:

    * CuPy backend: the `col2im_1d` CUDA kernel - one thread per input element gathers all its contributions,
    * otherwise (or with use_cuda_kernel=False): a vectorised loop over the K kernel taps; the slices written in one
      iteration never overlap, so `+=` is safe.

    The forward pass is the same as in Conv1D (also fixes padding=0, which crashed the original forward).
    """

    def __init__(
        self,
        filters: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        name: str | None = None,
        use_cuda_kernel: bool = True,
    ):
        super().__init__(filters, kernel_size, stride=stride, padding=padding, name=name)
        self.use_cuda_kernel = use_cuda_kernel

    def forward(self, x: Array, training: bool = True, mask: Array | None = None) -> Array:
        batch_size, in_channels, in_len = x.shape
        if self.padding > 0:
            x_padded = self.xp.pad(x, ((0, 0), (0, 0), (self.padding, self.padding)), mode="constant")
        else:
            x_padded = x
        out_len = (in_len + 2 * self.padding - self.kernel_size) // self.stride + 1
        s0, s1, s2 = x_padded.strides
        windows = self.xp.lib.stride_tricks.as_strided(
            x_padded,
            shape=(batch_size, out_len, in_channels, self.kernel_size),
            strides=(s0, s2 * self.stride, s1, s2),
        )
        output = self.xp.tensordot(windows, self.kernel, axes=((2, 3), (1, 2)))
        if training:
            self.x_padded = x_padded
            self.windows = windows
        return output.transpose(0, 2, 1) + self.bias

    def backward(self, output_gradient: Array) -> Array:
        xp = self.xp
        dbias = xp.sum(output_gradient, axis=(0, 2)).reshape(self.filters, 1)
        dkernel = xp.tensordot(output_gradient, self.windows, axes=((0, 2), (0, 1)))
        self.gradients = [dkernel, dbias]

        # contribution of every (window t, tap k) to the input: (B, out_len, C, K) - computed by cuBLAS / BLAS
        cols = xp.tensordot(output_gradient.transpose(0, 2, 1), self.kernel, axes=(2, 0))
        batch, in_channels, padded_len = self.x_padded.shape
        length = padded_len - 2 * self.padding

        if getattr(self, "use_cuda_kernel", True) and kernels_enabled(cols):
            return kernels.col2im_1d(
                xp.ascontiguousarray(cols), batch, in_channels, length, self.stride, self.padding
            )

        dx_padded = xp.zeros((batch, in_channels, padded_len), dtype=cols.dtype)
        out_len = cols.shape[1]
        span = self.stride * (out_len - 1) + 1
        for k in range(self.kernel_size):
            dx_padded[:, :, k : k + span : self.stride] += cols[:, :, :, k].transpose(0, 2, 1)
        return dx_padded[:, :, self.padding : self.padding + length]


class FusedBatchNormalization(BatchNormalization):
    """BatchNormalization (same axes and parameters as the original) with fused CUDA kernels.

    forward (training):  1 reduction pass (mean and variance together) + 1 element-wise pass,
    backward:            1 reduction pass (dbeta and dgamma together) + 1 element-wise pass,
    instead of ~10 (forward) and ~20 (backward) separate full-tensor operations in the original.
    Only x_norm is kept for the backward pass (the original also keeps x_centered).
    """

    def forward(self, x: Array, training: bool = True, **kwargs) -> Array:
        if not kernels_enabled(x):
            return super().forward(x, training=training, **kwargs)
        xp = self.xp
        x = xp.ascontiguousarray(x)
        if not training:
            inv_std = 1.0 / xp.sqrt(self.running_var + self.epsilon)
            return kernels.elementwise("bn_forward_infer")(x, self.running_mean, inv_std, self.gamma, self.beta)

        rows = x.size // x.shape[-1]
        # shifted moments: shifting by the running mean keeps the one-pass variance numerically stable
        shift = self.running_mean
        s1, s2 = kernels.column_dual_sum(x, None, shift, mode=0)
        delta = s1 / rows
        mean = shift + delta
        var = xp.maximum(s2 / rows - delta * delta, 0.0)

        self.running_mean = self.momentum * self.running_mean + (1 - self.momentum) * mean
        self.running_var = self.momentum * self.running_var + (1 - self.momentum) * var
        self.std_inv = 1.0 / xp.sqrt(var + self.epsilon)
        self.x_norm, y = kernels.elementwise("bn_forward_train")(x, mean, self.std_inv, self.gamma, self.beta)
        return y

    def backward(self, output_gradient: Array) -> Array:
        if not kernels_enabled(output_gradient) or self.x_centered is not None:
            # x_centered is only set by the original forward (NumPy path) - use the matching original backward
            return super().backward(output_gradient)
        xp = self.xp
        dy = xp.ascontiguousarray(output_gradient)
        rows = dy.size // dy.shape[-1]
        sum_dy, sum_dy_xn = kernels.column_dual_sum(dy, self.x_norm, None, mode=1)
        self.gradients = [sum_dy_xn, sum_dy]  # dgamma, dbeta
        scale = self.gamma * self.std_inv
        return kernels.elementwise("bn_backward")(dy, self.x_norm, scale, sum_dy / rows, sum_dy_xn / rows)


class FusedLeakyReLU(LeakyReLU):
    def forward(self, x: Array, training: bool = True, **kwargs) -> Array:
        if not kernels_enabled(x):
            return super().forward(x, training=training, **kwargs)
        self.input = x
        return kernels.elementwise("leaky_relu_forward")(x, self.alpha)

    def backward(self, output_gradient: Array) -> Array:
        if not kernels_enabled(self.input, output_gradient):
            return super().backward(output_gradient)
        return kernels.elementwise("leaky_relu_backward")(self.input, output_gradient, self.alpha)


class FusedELU(ELU):
    def forward(self, x: Array, training: bool = True, **kwargs) -> Array:
        if not kernels_enabled(x):
            return super().forward(x, training=training, **kwargs)
        self.input = x
        return kernels.elementwise("elu_forward")(x, self.alpha)

    def backward(self, output_gradient: Array) -> Array:
        if not kernels_enabled(self.input, output_gradient):
            return super().backward(output_gradient)
        return kernels.elementwise("elu_backward")(self.input, output_gradient, self.alpha)


class FusedAdam(Adam):
    """Adam with one fused kernel per parameter tensor (the original runs ~12 element-wise operations each)."""

    def update(self, layers) -> None:
        if backend.name != "cupy":
            return super().update(layers)
        self.t += 1
        # bias correction folded into the step size, computed on the host (no GPU round-trip)
        lr_t = self.learning_rate * math.sqrt(1.0 - self.beta2**self.t) / (1.0 - self.beta1**self.t)
        step = kernels.elementwise("adam_update")
        for layer in layers:
            if not getattr(layer, "trainable_weights", None) or not getattr(layer, "gradients", None):
                continue
            for i, (param, grad) in enumerate(zip(layer.trainable_weights, layer.gradients, strict=False)):
                key = (id(layer), i)
                if key not in self.m:
                    self.m[key] = self.xp.zeros_like(param)
                    self.v[key] = self.xp.zeros_like(param)
                if param.dtype != self.xp.float32:
                    raise TypeError(f"FusedAdam expects float32 parameters, got {param.dtype} in {layer.name}")
                step(grad, lr_t, self.beta1, self.beta2, self.epsilon, param, self.m[key], self.v[key])
        return None
