import numpy as np
import pytest

from roughvol.lstm import LSTM


def test_gradients_match_finite_differences(rng):
    net = LSTM(n_in=2, n_hidden=5, n_out=3, seed=1)
    X = rng.standard_normal((4, 7, 2))
    Y = rng.standard_normal((4, 3))
    _, g = net.loss_and_grads(X, Y)
    worst = 0.0
    for k, p in net.p.items():
        for _ in range(8):
            idx = tuple(rng.integers(0, s) for s in p.shape)
            old = p[idx]
            p[idx] = old + 1e-6
            lp = net.loss_and_grads(X, Y)[0]
            p[idx] = old - 1e-6
            lm = net.loss_and_grads(X, Y)[0]
            p[idx] = old
            num = (lp - lm) / 2e-6
            worst = max(worst, abs(num - g[k][idx]) / max(1e-8, abs(num) + abs(g[k][idx])))
    assert worst < 1e-5


def test_learns_an_ar1_process(rng):
    """Next value of an AR(1) with phi = 0.8 from a window of 10: the best possible
    MSE is the innovation variance, 1."""
    n, W, phi = 3000, 10, 0.8
    x = np.zeros(n)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + rng.standard_normal()
    sd = x.std()
    win = np.lib.stride_tricks.sliding_window_view(x[:-1], W)[:, :, None] / sd
    y = x[W:][:, None] / sd
    net = LSTM(1, 8, 1, seed=0).fit(win[:2000], y[:2000], win[2000:2500], y[2000:2500], epochs=60, lr=1e-2)
    test_mse = np.mean((net.predict(win[2500:]) - y[2500:]) ** 2) * sd**2
    assert test_mse == pytest.approx(1.0, abs=0.12)
    assert min(net.history) <= net.history[0]
