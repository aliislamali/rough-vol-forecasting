import numpy as np
import pytest

from roughvol.evaluate import default_lags, diebold_mariano, mse, newey_west_var, qlike


def test_qlike_basic():
    assert qlike(2.0, 2.0) == pytest.approx(0.0)
    assert np.all(qlike(np.array([1.0, 3.0]), np.array([2.0, 2.0])) > 0)
    assert qlike(1.0, 0.5) > qlike(1.0, 2.0)   # under-prediction costs more
    assert mse(3.0, 1.0) == 4.0


@pytest.mark.parametrize("loss", [qlike, mse])
def test_losses_are_robust_to_a_noisy_unbiased_proxy(loss, rng):
    """Patton (2011): with a proxy RV = IV * chi2_M / M, expected loss is still
    minimised by the forecast F = IV."""
    iv, M = 2.0, 13
    rv = iv * rng.chisquare(M, 400_000) / M
    grid = np.linspace(1.6, 2.4, 41)
    best = grid[np.argmin([loss(rv, F).mean() for F in grid])]
    assert best == pytest.approx(iv, abs=0.04)


def test_dm_statistic_matches_statsmodels_hac(rng):
    sm = pytest.importorskip("statsmodels.api")
    d = rng.standard_normal(500).cumsum() * 0.05 + rng.standard_normal(500)
    d = d - d.mean() + 0.1
    lags = 7
    stat, p = diebold_mariano(d, np.zeros_like(d), lags=lags)
    ref = sm.OLS(d, np.ones(len(d))).fit(cov_type="HAC", cov_kwds={"maxlags": lags, "use_correction": False})
    assert stat == pytest.approx(ref.tvalues[0], rel=1e-10)
    assert newey_west_var(d, 0) == pytest.approx(np.var(d) / len(d))


def test_dm_size_under_the_null(rng):
    rej = 0
    for _ in range(400):
        a, b = rng.standard_normal(300), rng.standard_normal(300)
        rej += diebold_mariano(a, b, h=1)[1] < 0.05
    assert 0.02 < rej / 400 < 0.09


def test_default_lags_cover_the_forecast_overlap():
    assert default_lags(1500, 1) == 7
    assert default_lags(1500, 20) == 26
