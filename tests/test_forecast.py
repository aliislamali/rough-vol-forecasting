from dataclasses import replace

import numpy as np
import pytest

from roughvol.forecast import MODELS, walk_forward
from roughvol.simulate import VolModel, simulate_market


@pytest.fixture(scope="module")
def small_market():
    return simulate_market(VolModel(kind="rough"), n_days=640, seed=7)


@pytest.fixture(scope="module")
def run(small_market):
    return walk_forward(small_market, start=420, refit_every=60, lstm_every=1000, seed=0)


def test_every_model_produces_positive_forecasts(small_market, run):
    F, info = run
    assert set(F) == set(MODELS)
    for m in F:
        for h, f in F[m].items():
            t = np.arange(420, len(small_market.rv) - h)
            assert np.all(np.isfinite(f[t])) and np.all(f[t] > 0), (m, h)
            assert np.all(np.isnan(f[:420]))
    assert len(info["H_naive"]) == len(info["refit_days"])
    assert 0 < np.mean(info["H_corrected"]) < 0.5


def test_no_look_ahead(small_market, run):
    """Rewrite all data after day t0; no forecast made on or before t0 may change."""
    F, _ = run
    t0 = 500
    rng = np.random.default_rng(1)
    shock = np.exp(rng.normal(0, 1.0, len(small_market.rv) - t0 - 1))
    mk2 = replace(
        small_market,
        rv=np.concatenate([small_market.rv[: t0 + 1], small_market.rv[t0 + 1 :] * shock]),
        ret=np.concatenate([small_market.ret[: t0 + 1], small_market.ret[t0 + 1 :] * np.sqrt(shock)]),
    )
    F2, _ = walk_forward(mk2, start=420, refit_every=60, lstm_every=1000, seed=0)
    for m in F:
        for h in F[m]:
            assert np.allclose(F[m][h][420 : t0 + 1], F2[m][h][420 : t0 + 1], rtol=1e-12), (m, h)
            assert not np.allclose(F[m][h][t0 + 1 : t0 + 30], F2[m][h][t0 + 1 : t0 + 30]), (m, h)


def test_true_H_model_only_for_rough_markets():
    mk = simulate_market(VolModel(kind="ou"), n_days=500, seed=0)
    F, _ = walk_forward(mk, start=420, refit_every=100, models=("RW", "Rough (true H)", "log-HAR"))
    assert set(F) == {"RW", "log-HAR"}
