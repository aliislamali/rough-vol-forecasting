import numpy as np
import pytest

from roughvol.simulate import VolModel, simulate_log_vol, simulate_market


def test_seed_determinism():
    a = simulate_market(VolModel(), n_days=50, burn_in=10, seed=3)
    b = simulate_market(VolModel(), n_days=50, burn_in=10, seed=3)
    assert np.array_equal(a.rv, b.rv) and np.array_equal(a.ret, b.ret)


@pytest.mark.parametrize("kind", ["rough", "ou", "two_factor"])
def test_realized_variance_is_unbiased_for_integrated_variance(kind):
    mk = simulate_market(VolModel(kind=kind), n_days=2000, seed=1)
    assert mk.rv.mean() / mk.iv.mean() == pytest.approx(1.0, abs=0.02)
    # daily returns: E[r_t^2] = E[IV_t]
    assert np.mean(mk.ret**2) / mk.iv.mean() == pytest.approx(1.0, abs=0.08)
    # coarser sampling is still unbiased, just noisier
    assert mk.rv_coarse[6].mean() / mk.iv.mean() == pytest.approx(1.0, abs=0.03)
    e5, e30 = np.log(mk.rv / mk.iv), np.log(mk.rv_coarse[6] / mk.iv)
    assert e30.std() > 2 * e5.std()


def test_rv_measurement_error_has_variance_about_2_over_M():
    """With smooth (OU) volatility the intraday variance is nearly constant, and
    RV/IV ~ chi^2_M / M, so Var(log RV - log IV) ~ 2 / M (delta method)."""
    mk = simulate_market(VolModel(kind="ou"), n_days=3000, seed=2)
    e = np.log(mk.rv / mk.iv)
    assert e.var() == pytest.approx(2 / mk.M, rel=0.1)


@pytest.mark.parametrize("kind", ["ou", "two_factor"])
def test_markov_stationary_variance(kind):
    m = VolModel(kind=kind)
    v = [np.var(simulate_log_vol(m, 200_000, 0.5, np.random.default_rng(s))) for s in range(10)]
    assert np.mean(v) == pytest.approx(m.stationary_var(), rel=0.08)


def test_fractional_ou_stationary_variance():
    """Var(X) = nu^2 Gamma(1+2H) / (2 alpha^{2H}) for the fractional OU process.
    Use a fast mean reversion so many independent stretches fit in one path."""
    m = VolModel(kind="rough", H=0.3, nu=0.3, alpha=0.2)
    rng = np.random.default_rng(5)
    x = simulate_log_vol(m, 400_000, 0.1, rng)[50_000:]
    assert np.mean(x**2) == pytest.approx(m.stationary_var(), rel=0.08)


def test_true_H():
    assert VolModel(kind="rough", H=0.07).true_H == 0.07
    assert VolModel(kind="ou").true_H == 0.5
    with pytest.raises(ValueError):
        simulate_log_vol(VolModel(kind="nope"), 10, 0.1, np.random.default_rng(0))
