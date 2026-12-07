import numpy as np
import pytest

from roughvol.garch import GarchFit, backcast, fit_garch, garch_variance, neg_loglik
from roughvol.simulate import VolModel, simulate_market

arch = pytest.importorskip("arch")


def _simulate_garch(n, omega, alpha, beta, rng):
    r = np.empty(n)
    s2 = omega / (1 - alpha - beta)
    for t in range(n):
        r[t] = np.sqrt(s2) * rng.standard_normal()
        s2 = omega + alpha * r[t] ** 2 + beta * s2
    return r


@pytest.fixture(scope="module")
def returns():
    return simulate_market(VolModel(), n_days=1500, seed=0).ret


@pytest.fixture(scope="module")
def arch_fit(returns):
    # arch's optimiser needs returns scaled to percent; parameters are scaled back
    res = arch.arch_model(returns * 100, mean="Zero", vol="GARCH", p=1, q=1, rescale=False).fit(disp="off")
    o, a, b = res.params.values
    return res, (o * 1e-4, a, b)


def test_loglik_matches_arch_at_the_same_parameters(returns, arch_fit):
    res, params = arch_fit
    ours = -neg_loglik(params, returns, backcast(returns))
    theirs = res.loglikelihood + len(returns) * np.log(100.0)  # undo the percent scaling
    assert ours == pytest.approx(theirs, abs=1e-6)


def test_qmle_matches_arch(returns, arch_fit):
    res, (o, a, b) = arch_fit
    f = fit_garch(returns)
    assert f.alpha == pytest.approx(a, abs=2e-3)
    assert f.beta == pytest.approx(b, abs=2e-3)
    assert f.omega == pytest.approx(o, rel=0.05)
    assert f.loglik >= res.loglikelihood + len(returns) * np.log(100.0) - 1e-4


def test_forecasts_match_arch(returns, arch_fit):
    res, (o, a, b) = arch_fit
    theirs = res.forecast(horizon=20, reindex=False).variance.values[-1] * 1e-4
    ours = GarchFit(o, a, b, 0.0).forecast(returns, horizons=(1, 2, 5, 20))
    for h in (1, 2, 5, 20):
        assert ours[h][-1] == pytest.approx(theirs[h - 1], rel=1e-8)


def test_recovers_true_parameters(rng):
    r = _simulate_garch(8000, 2e-6, 0.08, 0.9, rng)
    f = fit_garch(r)
    assert f.alpha == pytest.approx(0.08, abs=0.02)
    assert f.beta == pytest.approx(0.9, abs=0.03)
    assert f.persistence < 1


def test_variance_recursion_by_hand():
    r = np.array([0.01, -0.02, 0.015])
    o, a, b, bc = 1e-6, 0.1, 0.8, 2e-4
    s2 = garch_variance(r, o, a, b, bc)
    exp0 = o + a * bc + b * bc
    exp1 = o + a * r[0] ** 2 + b * exp0
    assert s2[:2] == pytest.approx([exp0, exp1])
    assert len(s2) == 4
