import pickle

import numpy as np

from src.loss.cross_entropy import CrossEntropy


def _batch(seed=0, n=6, k=4):
    rng = np.random.default_rng(seed)
    logits = rng.standard_normal((n, k))
    p = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    y = np.eye(k)[rng.integers(0, k, n)]
    return p, y


def test_unit_weights_equal_plain_cross_entropy():
    p, y = _batch()
    plain, weighted = CrossEntropy(), CrossEntropy(class_weights=np.ones(4))
    np.testing.assert_allclose(weighted.forward(p, y), plain.forward(p, y), rtol=1e-6)
    np.testing.assert_allclose(weighted.backward(p, y), plain.backward(p, y), rtol=1e-6)


def test_weighted_forward_value():
    p, y = _batch()
    w = np.array([1.0, 2.0, 0.5, 3.0])
    sample_w = w[y.argmax(axis=1)]
    expected = np.sum(sample_w * -np.log(p[y.astype(bool)])) / sample_w.sum()
    np.testing.assert_allclose(CrossEntropy(class_weights=w).forward(p, y), expected, rtol=1e-5)


def test_weighted_backward_matches_numerical_gradient():
    p, y = _batch()
    loss = CrossEntropy(class_weights=np.array([1.0, 2.0, 0.5, 3.0]))
    eps = 1e-3  # forward() returns float32, so a tiny eps would only measure rounding noise
    numerical = np.zeros_like(p)
    for i in range(p.shape[0]):
        for j in range(p.shape[1]):
            p_plus, p_minus = p.copy(), p.copy()
            p_plus[i, j] += eps
            p_minus[i, j] -= eps
            numerical[i, j] = (float(loss.forward(p_plus, y)) - float(loss.forward(p_minus, y))) / (2 * eps)
    np.testing.assert_allclose(loss.backward(p, y), numerical, rtol=1e-3, atol=1e-3)


def test_loss_pickled_without_class_weights_still_works():
    """Models saved before class weights were added unpickle a CrossEntropy without that attribute."""
    loss = CrossEntropy()
    del loss.class_weights
    restored = pickle.loads(pickle.dumps(loss))
    p, y = _batch()
    assert np.isfinite(restored.forward(p, y))
