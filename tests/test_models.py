import numpy as np
import pytest

from roughvol.models import har_features, lag_matrix, ols, ridge, ridge_cv, trailing_mean, training_rows


def test_trailing_mean_and_har_features():
    x = np.arange(30, dtype=float)
    assert np.isnan(trailing_mean(x, 5)[3])
    assert trailing_mean(x, 5)[10] == pytest.approx(np.mean(x[6:11]))
    F = har_features(x)
    assert F[25] == pytest.approx([25, np.mean(x[21:26]), np.mean(x[4:26])])


def test_lag_matrix():
    x = np.arange(6, dtype=float)
    L = lag_matrix(x, 3)
    assert L[4] == pytest.approx([4, 3, 2])
    assert np.isnan(L[1, 2])


def test_training_rows_respect_the_information_set():
    rows = training_rows(1000, T=500, h=5, first=21)
    assert rows[0] == 21 and rows[-1] + 5 == 500


def test_ols_matches_statsmodels(rng):
    sm = pytest.importorskip("statsmodels.api")
    X = rng.standard_normal((300, 3))
    y = 0.5 + X @ [1.0, -2.0, 0.3] + rng.standard_normal(300)
    ours = ols(X, y)
    theirs = sm.OLS(y, sm.add_constant(X)).fit()
    assert np.concatenate([[ours.intercept], ours.coef]) == pytest.approx(theirs.params, abs=1e-10)
    assert ours.resid_var == pytest.approx(theirs.ssr / 300)


@pytest.mark.parametrize("alpha", [0.01, 1.0, 100.0])
def test_ridge_matches_sklearn(alpha, rng):
    sk = pytest.importorskip("sklearn.linear_model")
    X = rng.standard_normal((200, 15))
    y = X[:, 0] - X[:, 3] + 2.0 + rng.standard_normal(200)
    ours = ridge(X, y, alpha)
    theirs = sk.Ridge(alpha=alpha).fit(X, y)
    assert ours.coef == pytest.approx(theirs.coef_, abs=1e-9)
    assert ours.intercept == pytest.approx(theirs.intercept_, abs=1e-9)


def test_ridge_cv_shrinks_noise_features(rng):
    X = rng.standard_normal((400, 50))
    y = X[:, 0] + rng.standard_normal(400)
    f = ridge_cv(X, y)
    assert abs(f.coef[0]) > 5 * np.abs(f.coef[1:]).mean()
    assert f.alpha > 0.1
