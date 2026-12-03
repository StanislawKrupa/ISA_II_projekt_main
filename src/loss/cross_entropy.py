import numpy as np

from src.types import Array

from .base import Loss


class CrossEntropy(Loss):
    """Categorical cross-entropy for one-hot targets.

    class_weights (optional, one value per class) scales each sample's loss by the weight of its true class.
    The result is normalised by the sum of the weights in the batch (same convention as PyTorch), so with all
    weights equal to 1 it is exactly the plain mean cross-entropy.
    """

    def __init__(self, class_weights=None):
        self.class_weights = None if class_weights is None else np.asarray(class_weights, dtype=np.float32)

    def _sample_weights(self, y_true: Array):
        # getattr: models pickled before class weights existed have no such attribute
        weights = getattr(self, "class_weights", None)
        if weights is None:
            return None
        return y_true @ self.xp.asarray(weights, dtype=y_true.dtype)  # weight of each sample's true class

    def forward(self, y_pred: Array, y_true: Array) -> Array:
        y_pred_clipped = self.xp.clip(y_pred, 1e-7, 1 - 1e-7)
        per_sample = -self.xp.sum(y_true * self.xp.log(y_pred_clipped), axis=1)
        w = self._sample_weights(y_true)
        if w is None:
            return self.xp.mean(per_sample, dtype=self.xp.float32)
        return (self.xp.sum(w * per_sample) / self.xp.sum(w)).astype(self.xp.float32)

    def backward(self, y_pred: Array, y_true: Array) -> Array:
        y_pred_clipped = self.xp.clip(y_pred, 1e-7, 1 - 1e-7)
        w = self._sample_weights(y_true)
        if w is None:
            grad = -(y_true / y_pred_clipped) / y_true.shape[0]
        else:
            grad = -(w[:, None] * y_true / y_pred_clipped) / self.xp.sum(w)
        return grad.astype(self.xp.float32, copy=False)
