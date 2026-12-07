import numpy as np
import pytest

from roughvol.fbm import fbm
from roughvol.hurst import averaged_variogram_shape, hurst_corrected, hurst_naive, variogram, zeta


@pytest.mark.parametrize("H", [0.1, 0.3, 0.7])
def test_naive_estimator_recovers_H_on_clean_fbm(H, rng):
    est = [hurst_naive(0.6 * fbm(5000, H, 1.0, rng)) for _ in range(5)]
    assert np.mean([e.H for e in est]) == pytest.approx(H, abs=0.02)
    assert np.mean([e.nu for e in est]) == pytest.approx(0.6, rel=0.06)


def test_zeta_is_linear_in_q_for_fbm(rng):
    H, qs = 0.15, np.array([0.5, 1.0, 1.5, 2.0, 3.0])
    z = np.mean([zeta(fbm(5000, H, 1.0, rng), qs) for _ in range(5)], axis=0)
    h_q = z / qs                                   # monofractal: zeta_q / q is the same H for every q
    assert np.ptp(h_q) < 0.01
    assert np.mean(h_q) == pytest.approx(H, abs=0.015)


def test_variogram_definition():
    y = np.array([0.0, 1.0, 3.0, 6.0])
    assert variogram(y, [1, 2], 2.0) == pytest.approx([(1 + 4 + 9) / 3, (9 + 25) / 2])


def test_averaged_shape_closed_forms():
    D = np.arange(1, 20)
    assert averaged_variogram_shape(D, 0.5) == pytest.approx(D - 1 / 3)      # averaged Brownian motion
    # for large D, averaging is a constant downward shift: g_H(D) ~ D^{2H} - 2 / ((2H+1)(2H+2))
    for H in (0.1, 0.3):
        D = np.array([50.0, 1000.0])
        shift = 2 / ((2 * H + 1) * (2 * H + 2))
        assert averaged_variogram_shape(D, H) == pytest.approx(D ** (2 * H) - shift, abs=2e-3)


def test_averaged_shape_matches_monte_carlo(rng):
    H, K, n_days = 0.1, 50, 800
    vals = []
    for _ in range(20):
        w = fbm(K * n_days, H, 1.0 / K, rng)[1:].reshape(n_days, K).mean(1)
        vals.append(variogram(w, [1, 2, 5, 10]))
    assert np.mean(vals, axis=0) == pytest.approx(averaged_variogram_shape([1, 2, 5, 10], H), rel=0.06)


def _daily_rv_like(H, rng, n_days=3000, K=40, noise_sd=0.16):
    """Daily averages of nu * fBm plus independent measurement noise."""
    y = 0.6 * fbm(K * n_days, H, 1.0 / K, rng)[1:].reshape(n_days, K).mean(1)
    return y + noise_sd * rng.standard_normal(n_days)


@pytest.mark.parametrize("H", [0.1, 0.3])
def test_corrected_estimator_removes_integration_and_noise_bias(H, rng):
    ys = [_daily_rv_like(H, rng) for _ in range(6)]
    naive = np.mean([hurst_naive(y).H for y in ys])
    corr = [hurst_corrected(y) for y in ys]
    assert np.mean([c.H for c in corr]) == pytest.approx(H, abs=0.03)
    assert np.mean([c.noise_var for c in corr]) == pytest.approx(0.16**2, rel=0.35)
    assert abs(naive - H) > 0.04      # the naive estimate is visibly biased here


def test_corrected_on_spot_series_without_integration(rng):
    ys = [0.6 * fbm(5000, 0.2, 1.0, rng) + 0.4 * rng.standard_normal(5001) for _ in range(6)]
    assert np.mean([hurst_corrected(y, integrated=False).H for y in ys]) == pytest.approx(0.2, abs=0.03)
    assert np.mean([hurst_naive(y).H for y in ys]) < 0.16   # noise makes the naive estimate too rough
