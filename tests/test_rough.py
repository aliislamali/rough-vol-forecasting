import numpy as np
import pytest
from scipy.integrate import quad
from scipy.linalg import solve_toeplitz

from roughvol.fbm import fgn_autocov
from roughvol.rough import _cell_integrals, c_H, kernel, rough_predict, rough_weights


@pytest.mark.parametrize("H", [0.05, 0.1, 0.3, 0.45])
@pytest.mark.parametrize("D", [1.0, 5.0, 20.0])
def test_kernel_integrates_to_one(H, D):
    # int_0^inf k_D(u) du: split at D, handle the u^{-(H+1/2)} singularity with quad's algebraic weight
    f = lambda u: np.cos(H * np.pi) / np.pi * D ** (H + 0.5) / (u + D)  # noqa: E731
    head = quad(f, 0, D, weight="alg", wvar=(-(H + 0.5), 0))[0]
    tail = quad(lambda u: kernel(u, H, D), D, np.inf)[0]
    assert head + tail == pytest.approx(1.0, abs=1e-8)


@pytest.mark.parametrize("H", [0.03, 0.1, 0.3, 0.45])
def test_cell_integrals_match_quad(H):
    D = 3.0
    ours = _cell_integrals(H, D, 30)
    ref = [quad(lambda u: 1 / (u + D), 0, 1, weight="alg", wvar=(-(H + 0.5), 0))[0]]
    ref += [quad(lambda u: u ** (-(H + 0.5)) / (u + D), k, k + 1)[0] for k in range(1, 30)]
    assert ours == pytest.approx(ref, rel=1e-6)


def test_weights_properties():
    w = rough_weights(0.1, 1.0, 500)
    assert w.sum() == pytest.approx(1.0)
    assert np.all(np.diff(w) < 0)                  # decreasing in the lag
    assert w[0] > 0.3                              # heavy weight on today ...
    assert w[20:].sum() > 0.05                     # ... and a long power-law tail
    assert rough_weights(0.49, 1.0, 500)[0] > 0.9   # H -> 1/2: random walk
    # longer horizons look further back
    assert rough_weights(0.1, 20.0, 500)[0] < rough_weights(0.1, 1.0, 500)[0]
    with pytest.raises(ValueError):
        rough_weights(0.6)


def test_c_H():
    assert c_H(0.5) == pytest.approx(1.0)        # Brownian motion: Var = D
    assert 0 < c_H(0.1) < c_H(0.3) < 1


@pytest.mark.parametrize("H", [0.1, 0.3])
def test_formulas_match_exact_gaussian_conditioning(H):
    """Condition the next D = 1 of fBm on a long past of increments on a fine grid
    (exact Gaussian projection, solved as a Toeplitz system). As the grid gets finer
    and the past longer, the conditional variance must approach c_H D^{2H} and the
    weights on past increments must approach minus the tail integral of the kernel."""
    K, L = 20, 100                                 # 20 steps per unit time, 100 units of past
    n, d = K * L, 1.0 / K
    g = lambda k: fgn_autocov(k, H) * d ** (2 * H)  # noqa: E731
    lags = np.arange(n)
    cross = sum(g(lags + 1 + i) for i in range(K))   # Cov(past increment at lag j, future sum)
    a = solve_toeplitz(g(lags), cross)
    var_future = K * g(0) + 2 * sum((K - k) * g(k) for k in range(1, K))
    assert var_future - cross @ a == pytest.approx(c_H(H), rel=0.015)
    for v in (2.0, 10.0):
        j = int(v / d)
        tail = quad(lambda u: kernel(u, H, 1.0), (j + 0.5) * d, np.inf)[0]
        assert a[j] == pytest.approx(-tail, rel=0.05)   # converges slowly in the grid step (3.8% at H = 0.1)


def test_rough_predict_is_causal_and_a_weighted_average(rng):
    y = rng.standard_normal(800).cumsum()
    p = rough_predict(y, 0.1, 1.0, n_lags=200)
    w = rough_weights(0.1, 1.0, 200)
    t = 500
    assert p[t] == pytest.approx(np.dot(w, y[t::-1][:200]))
    y2 = y.copy()
    y2[t + 1 :] += 100.0
    assert np.array_equal(rough_predict(y2, 0.1, 1.0, n_lags=200)[: t + 1], p[: t + 1])
    assert rough_predict(np.full(50, 3.0), 0.2, 5.0) == pytest.approx(np.full(50, 3.0))   # constant in, constant out
