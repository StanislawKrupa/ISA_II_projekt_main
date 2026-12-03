"""Hand-written CUDA C++ kernels, compiled at runtime by NVRTC through CuPy (no C++ toolchain needed).

Why: profiling showed that on the GPU the time goes mostly to memory-bound layers (BatchNorm, activations, Adam).
Written with plain CuPy array expressions, every operator is a separate kernel that reads and writes the whole
tensor from GPU memory - e.g. BatchNorm backward makes ~20 full passes. A fused kernel does the same maths in
1-2 passes. The Conv1D input gradient additionally needs a "col2im" kernel that sums overlapping windows
correctly (the original NumPy/CuPy implementation loses those sums - see src/cuda/layers.py).

Kernels are compiled lazily on first use and cached per process (they are not stored on the layers, so models
stay picklable).
"""

from functools import cache

THREADS = 256
REDUCE_COLS = 32  # columns per block in the column reductions (one warp -> coalesced reads)
REDUCE_ROWS = 8  # rows of threads per block
MAX_ROW_BLOCKS = 64  # cap on blocks along the reduced dimension (more blocks -> more atomics)

# --------------------------------------------------------------------------------------------------------------
# Column reduction for BatchNormalization.
# The tensor is viewed as a row-major matrix (M, N): N = last axis (the axis BatchNormalization keeps), M = rest.
# Every block handles 32 neighbouring columns (threadIdx.x -> column, so a warp reads 32 consecutive floats) and a
# strided subset of rows (threadIdx.y + grid-stride loop). Partial sums are reduced in shared memory and the block
# result is added to the global per-column sum with one atomicAdd per column.
#   mode 0: s1 += (a - shift), s2 += (a - shift)^2          -> mean and variance in ONE pass (shifted moments)
#   mode 1: s1 += a,           s2 += a * b                  -> sum(dy) and sum(dy * x_norm) for the backward pass
# --------------------------------------------------------------------------------------------------------------
COLUMN_REDUCE_SRC = r"""
extern "C" __global__
void column_dual_sum(const float* __restrict__ a, const float* __restrict__ b, const float* __restrict__ shift,
                     float* __restrict__ s1, float* __restrict__ s2,
                     const long long M, const int N, const int mode)
{
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    float acc1 = 0.0f, acc2 = 0.0f;
    if (col < N) {
        const float sh = (mode == 0) ? shift[col] : 0.0f;
        for (long long row = (long long)blockIdx.y * blockDim.y + threadIdx.y; row < M;
             row += (long long)gridDim.y * blockDim.y) {
            const long long i = row * N + col;
            if (mode == 0) {
                const float d = a[i] - sh;
                acc1 += d;
                acc2 += d * d;
            } else {
                const float g = a[i];
                acc1 += g;
                acc2 += g * b[i];
            }
        }
    }
    __shared__ float sh1[8][33];  // [REDUCE_ROWS][REDUCE_COLS + 1] - +1 avoids shared-memory bank conflicts
    __shared__ float sh2[8][33];
    sh1[threadIdx.y][threadIdx.x] = acc1;
    sh2[threadIdx.y][threadIdx.x] = acc2;
    __syncthreads();
    if (threadIdx.y == 0 && col < N) {
        for (int r = 1; r < blockDim.y; ++r) {
            acc1 += sh1[r][threadIdx.x];
            acc2 += sh2[r][threadIdx.x];
        }
        atomicAdd(&s1[col], acc1);
        atomicAdd(&s2[col], acc2);
    }
}
"""

# --------------------------------------------------------------------------------------------------------------
# col2im for Conv1D backward (input gradient).
# cols[b, t, c, k] = sum_f grad_out[b, f, t] * W[f, c, k]   (computed by cuBLAS via tensordot)
# dx[b, c, i]      = sum over all (t, k) with t*stride + k == i + pad of cols[b, t, c, k]
# One thread per output element GATHERS its contributions - no write conflicts, so no atomics are needed and
# overlapping windows (stride < kernel_size) are summed correctly.
# --------------------------------------------------------------------------------------------------------------
COL2IM_SRC = r"""
extern "C" __global__
void col2im_1d(const float* __restrict__ cols, float* __restrict__ dx,
               const int B, const int C, const int L, const int out_len, const int K,
               const int stride, const int pad)
{
    const long long total = (long long)B * C * L;
    for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (long long)gridDim.x * blockDim.x) {
        const int i = (int)(idx % L);
        const int c = (int)((idx / L) % C);
        const long long b = idx / ((long long)L * C);
        const int ip = i + pad;                      // position in the padded input
        int t_hi = ip / stride;                      // largest window start <= ip
        if (t_hi > out_len - 1) t_hi = out_len - 1;
        const int first = ip - K + 1;                // smallest window start that still covers ip
        const int t_lo = first <= 0 ? 0 : (first + stride - 1) / stride;
        float acc = 0.0f;
        for (int t = t_lo; t <= t_hi; ++t) {
            const int k = ip - t * stride;
            acc += cols[((b * out_len + t) * C + c) * K + k];
        }
        dx[idx] = acc;
    }
}
"""

# --------------------------------------------------------------------------------------------------------------
# Element-wise kernels (CuPy ElementwiseKernel = CUDA C++ body, CuPy generates the indexing and broadcasting).
# --------------------------------------------------------------------------------------------------------------
ELEMENTWISE = {
    # BatchNorm forward (training): stores x_norm for the backward pass and returns y - 1 read, 2 writes
    "bn_forward_train": (
        "float32 x, float32 mean, float32 inv_std, float32 gamma, float32 beta",
        "float32 x_norm, float32 y",
        "x_norm = (x - mean) * inv_std; y = gamma * x_norm + beta;",
    ),
    # BatchNorm forward (inference): running statistics
    "bn_forward_infer": (
        "float32 x, float32 mean, float32 inv_std, float32 gamma, float32 beta",
        "float32 y",
        "y = gamma * (x - mean) * inv_std + beta;",
    ),
    # BatchNorm backward: dx = gamma * inv_std * (dy - mean(dy) - x_norm * mean(dy * x_norm))
    "bn_backward": (
        "float32 dy, float32 x_norm, float32 scale, float32 mean_dy, float32 mean_dy_xn",
        "float32 dx",
        "dx = scale * (dy - mean_dy - x_norm * mean_dy_xn);",
    ),
    "leaky_relu_forward": ("float32 x, float32 alpha", "float32 y", "y = x > 0.0f ? x : alpha * x;"),
    "leaky_relu_backward": (
        "float32 x, float32 dy, float32 alpha",
        "float32 dx",
        "dx = x > 0.0f ? dy : alpha * dy;",
    ),
    "elu_forward": ("float32 x, float32 alpha", "float32 y", "y = x > 0.0f ? x : alpha * (expf(x) - 1.0f);"),
    "elu_backward": (
        "float32 x, float32 dy, float32 alpha",
        "float32 dx",
        "dx = x > 0.0f ? dy : dy * alpha * expf(x);",
    ),
    # Adam: one pass updates m, v and the parameter in place (lr_t already contains the bias correction)
    "adam_update": (
        "float32 grad, float32 lr_t, float32 beta1, float32 beta2, float32 eps",
        "float32 param, float32 m, float32 v",
        """
        m = beta1 * m + (1.0f - beta1) * grad;
        v = beta2 * v + (1.0f - beta2) * grad * grad;
        param = param - lr_t * m / (sqrtf(v) + eps);
        """,
    ),
}


def _cupy():
    import cupy  # noqa: PLC0415 - imported lazily, the module must import on machines without CuPy

    return cupy


@cache
def raw_kernel(name: str):
    cp = _cupy()
    sources = {"column_dual_sum": COLUMN_REDUCE_SRC, "col2im_1d": COL2IM_SRC}
    return cp.RawKernel(sources[name], name)


@cache
def elementwise(name: str):
    cp = _cupy()
    in_params, out_params, body = ELEMENTWISE[name]
    return cp.ElementwiseKernel(in_params, out_params, body, name)


def column_dual_sum(a, b, shift, mode: int):
    """Per-column (last axis) sums of a contiguous float32 tensor - see COLUMN_REDUCE_SRC."""
    cp = _cupy()
    n = a.shape[-1]
    m = a.size // n
    s1 = cp.zeros(n, dtype=cp.float32)
    s2 = cp.zeros(n, dtype=cp.float32)
    dummy = s1  # unused pointer for the argument the selected mode does not read
    grid_x = (n + REDUCE_COLS - 1) // REDUCE_COLS
    grid_y = max(1, min(MAX_ROW_BLOCKS, (m + REDUCE_ROWS - 1) // REDUCE_ROWS))
    raw_kernel("column_dual_sum")(
        (grid_x, grid_y),
        (REDUCE_COLS, REDUCE_ROWS),
        (
            a,
            b if b is not None else dummy,
            shift if shift is not None else dummy,
            s1,
            s2,
            cp.int64(m),
            cp.int32(n),
            cp.int32(mode),
        ),
    )
    return s1, s2


def col2im_1d(cols, batch: int, channels: int, length: int, stride: int, pad: int):
    """cols (B, out_len, C, K) float32 contiguous -> dx (B, C, L)."""
    cp = _cupy()
    out_len, k = cols.shape[1], cols.shape[3]
    dx = cp.empty((batch, channels, length), dtype=cp.float32)
    total = dx.size
    blocks = min((total + THREADS - 1) // THREADS, 65535)
    raw_kernel("col2im_1d")(
        (blocks,),
        (THREADS,),
        (
            cols,
            dx,
            cp.int32(batch),
            cp.int32(channels),
            cp.int32(length),
            cp.int32(out_len),
            cp.int32(k),
            cp.int32(stride),
            cp.int32(pad),
        ),
    )
    return dx
