"""Training-step profiler: time of forward / backward of every layer, the loss and the optimizer update.

GPU kernels run asynchronously - a Python timer around a CuPy call only measures the kernel *launch*. The profiler
therefore synchronises the device before and after every timed call, so the time is attributed to the layer that
really spent it. The synchronisation itself costs a little, so the per-layer totals add up to slightly more than an
un-instrumented step; use `time_train_steps` for end-to-end timings.

Usage:
    df, total = profile_train_steps(model, x, y, mask, steps=10)
    by_category(df)
"""

import time
from collections import defaultdict

import pandas as pd

from src.backend import backend
from src.layers.activation.dropout import Dropout
from src.layers.activation.softmax import Softmax
from src.layers.batch_normalization import BatchNormalization
from src.layers.conv1d import Conv1D
from src.layers.dense import Dense
from src.layers.global_concat_pool import GlobalConcatPool1D
from src.layers.masked_global_average import MaskedGlobalAveragePool1D

CATEGORY_ORDER = ["Conv1D", "BatchNorm", "Activations", "Dropout", "Pooling", "Dense", "Softmax", "Loss", "Optimizer"]


def synchronize() -> None:
    """Wait until all queued GPU work has finished (no-op on the NumPy backend)."""
    if backend.name == "cupy":
        backend.xp.cuda.Device().synchronize()


def category(layer) -> str:
    # isinstance -> the Fused* subclasses land in the same category as the original layers
    for cls, name in [
        (Conv1D, "Conv1D"),
        (BatchNormalization, "BatchNorm"),
        (Dense, "Dense"),
        (Dropout, "Dropout"),
        ((GlobalConcatPool1D, MaskedGlobalAveragePool1D), "Pooling"),
        (Softmax, "Softmax"),
    ]:
        if isinstance(layer, cls):
            return name
    return "Activations"


class LayerProfiler:
    """Context manager - while active, every layer.forward / layer.backward, loss and optimizer.update are timed."""

    def __init__(self, model, sync: bool = True):
        self.model = model
        self.sync = sync
        self.seconds: dict[tuple, float] = defaultdict(float)
        self.calls: dict[tuple, int] = defaultdict(int)
        self._patched: list[tuple[object, str]] = []

    def _wrap(self, obj, method: str, key: tuple) -> None:
        original = getattr(obj, method)

        def timed(*args, **kwargs):
            if self.sync:
                synchronize()
            start = time.perf_counter()
            result = original(*args, **kwargs)
            if self.sync:
                synchronize()
            self.seconds[key] += time.perf_counter() - start
            self.calls[key] += 1
            return result

        setattr(obj, method, timed)  # instance attribute shadows the class method
        self._patched.append((obj, method))

    def __enter__(self):
        for index, layer in enumerate(self.model.layers):
            name = layer.name or f"{type(layer).__name__}_{index}"
            for phase in ("forward", "backward"):
                self._wrap(layer, phase, (index, name, type(layer).__name__, category(layer), phase))
        n = len(self.model.layers)
        self._wrap(self.model.loss, "forward", (n, "loss", type(self.model.loss).__name__, "Loss", "forward"))
        self._wrap(self.model.loss, "backward", (n, "loss", type(self.model.loss).__name__, "Loss", "backward"))
        self._wrap(
            self.model.optimizer, "update", (n + 1, "optimizer", type(self.model.optimizer).__name__, "Optimizer", "update")
        )
        return self

    def __exit__(self, *exc) -> None:
        for obj, method in self._patched:
            delattr(obj, method)  # back to the class method
        self._patched.clear()

    def reset(self) -> None:
        self.seconds.clear()
        self.calls.clear()

    def table(self, steps: int, total_seconds: float | None = None) -> pd.DataFrame:
        rows = [
            {
                "order": key[0],
                "layer": key[1],
                "class": key[2],
                "category": key[3],
                "phase": key[4],
                "ms/step": 1000 * sec / steps,
            }
            for key, sec in self.seconds.items()
        ]
        df = pd.DataFrame(rows).sort_values(["order", "phase"], ascending=[True, False]).reset_index(drop=True)
        total = total_seconds if total_seconds is not None else sum(self.seconds.values())
        df["share %"] = 100 * df["ms/step"] / (1000 * total / steps)
        return df.drop(columns="order")


def _batch_args(x, y, mask):
    xp = backend.xp
    return (
        backend.asarray(x, dtype=xp.float32),
        backend.asarray(y, dtype=xp.float32),
        backend.asarray(mask, dtype=xp.float32) if mask is not None else None,
    )


def profile_train_steps(model, x, y, mask=None, steps: int = 10, warmup: int = 2) -> tuple[pd.DataFrame, float]:
    """Run `warmup` + `steps` training steps on one batch; returns (per-layer table, seconds per step).

    Warm-up steps build the layers and compile the GPU kernels (NVRTC) - they are not measured.
    The model's weights ARE updated, use a throw-away model.
    """
    x, y, mask = _batch_args(x, y, mask)
    for _ in range(warmup):
        model.train_step(x, y, mask=mask)
    with LayerProfiler(model) as prof:
        synchronize()
        start = time.perf_counter()
        for _ in range(steps):
            model.train_step(x, y, mask=mask)
        synchronize()
        total = time.perf_counter() - start
        df = prof.table(steps, total)
    model.clear_cache()
    return df, total / steps


def time_train_steps(model, x, y, mask=None, steps: int = 20, warmup: int = 2, repeats: int = 3) -> float:
    """End-to-end seconds per training step without per-layer synchronisation (best of `repeats`)."""
    x, y, mask = _batch_args(x, y, mask)
    for _ in range(warmup):
        model.train_step(x, y, mask=mask)
    best = float("inf")
    for _ in range(repeats):
        synchronize()
        start = time.perf_counter()
        for _ in range(steps):
            model.train_step(x, y, mask=mask)
        synchronize()
        best = min(best, (time.perf_counter() - start) / steps)
    model.clear_cache()
    return best


def by_category(df: pd.DataFrame) -> pd.DataFrame:
    """Sum the per-layer table per category and phase (rows: category, columns: forward/backward/update)."""
    out = df.pivot_table(index="category", columns="phase", values="ms/step", aggfunc="sum", fill_value=0.0)
    out = out.reindex([c for c in CATEGORY_ORDER if c in out.index])
    out["total ms/step"] = out.sum(axis=1)
    # step time recovered from the table: share % = ms/step / step_ms * 100
    step_ms = df["ms/step"].sum() * 100 / df["share %"].sum()
    out.loc["Overhead (Python, masks, sync)"] = 0.0
    out.loc["Overhead (Python, masks, sync)", "total ms/step"] = max(step_ms - out["total ms/step"].sum(), 0.0)
    out["share %"] = 100 * out["total ms/step"] / step_ms
    out.columns.name = None
    return out


def time_call(fn, *args, repeats: int = 20, warmup: int = 3) -> float:
    """Median seconds of fn(*args) with device synchronisation - for micro-benchmarks of single operations."""
    for _ in range(warmup):
        fn(*args)
    synchronize()
    samples = []
    for _ in range(repeats):
        synchronize()
        start = time.perf_counter()
        fn(*args)
        synchronize()
        samples.append(time.perf_counter() - start)
    samples.sort()
    return samples[len(samples) // 2]
