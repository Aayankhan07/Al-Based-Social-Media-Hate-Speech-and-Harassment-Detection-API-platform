import numpy as np

from moderation_ml.image.fusion import (
    LABELS,
    fuse,
    harm_score,
    head_proba,
    proba_matrix,
    train_head,
    tune_alpha,
)


def _data(n=400, dim=16, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 4, n)
    centers = rng.normal(size=(4, dim)) * 3
    img = centers[y] + rng.normal(size=(n, dim))
    txt = rng.normal(size=(n, dim))
    return img.astype(np.float32), txt.astype(np.float32), y


def test_head_learns_separable_classes():
    img, txt, y = _data()
    head = train_head(img[:300], txt[:300], y[:300], epochs=40)
    p = head_proba(head, img[300:], txt[300:])
    assert p.shape == (100, 4)
    np.testing.assert_allclose(p.sum(1), 1.0, atol=1e-5)
    assert (p.argmax(1) == y[300:]).mean() > 0.9


def test_fuse_uses_head_only_without_text():
    t = np.array([[1.0, 0, 0, 0], [1.0, 0, 0, 0]])
    h = np.array([[0, 0, 0, 1.0], [0, 0, 0, 1.0]])
    out = fuse(t, h, np.array([True, False]), alpha=0.5)
    np.testing.assert_allclose(out[0], [0.5, 0, 0, 0.5])
    np.testing.assert_allclose(out[1], [0, 0, 0, 1.0])
    np.testing.assert_allclose(harm_score(out), [0.5, 0.0])


def test_tune_alpha_prefers_the_informative_branch():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 200) * 3  # 0 = hate, 3 = neutral
    perfect = np.zeros((200, 4))
    perfect[np.arange(200), y] = 1.0
    noise = rng.dirichlet(np.ones(4), 200)
    has = np.ones(200, bool)
    # Several alphas can reach AUROC 1.0; ties go to the one closest to 0.5.
    assert tune_alpha(perfect, noise, has, y) >= 0.5
    assert tune_alpha(noise, perfect, has, y) <= 0.5
    assert tune_alpha(perfect, perfect, has, y) == 0.5


def test_proba_matrix_orders_labels():
    m = proba_matrix([{"neutral": 0.7, "hate": 0.1, "offensive": 0.1, "harassment": 0.1}])
    assert LABELS == ("hate", "offensive", "harassment", "neutral")
    np.testing.assert_allclose(m, [[0.1, 0.1, 0.1, 0.7]])
