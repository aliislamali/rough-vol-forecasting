"""Linear forecasting models of realized variance: HAR and ridge on many lags.

Notation: y_t = log RV_t. A forecast made at the end of day t for day t + h.

HAR (Corsi, 2009): today's RV, the last week's average and the last month's
average, a crude three-bucket approximation to long memory:

    target_{t+h} = b0 + b_d x_t + b_w mean(x_{t-4..t}) + b_m mean(x_{t-21..t}) + error,

fitted by OLS, either on levels (x = RV, the original) or on logs (x = y). A log
forecast is turned into a variance forecast with the lognormal correction
exp(yhat + s^2 / 2), where s^2 is the in-sample residual variance. Why that is the
right correction even though y is a *noisy* log RV: if y = log IV + e with
E[e^e] = 1, then E[y] = E[log IV] - Var(e)/2 and s^2 includes Var(e), so the two
Var(e)/2 terms cancel and exp(yhat + s^2/2) estimates E[IV] = E[RV].

Ridge on lags: the same idea with no buckets, target on y_t, ..., y_{t-L+1}
with an L2 penalty chosen on a time-ordered validation split. With L = 100 it
can, in principle, learn the shape of the rough kernel from data.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

RIDGE_ALPHAS = np.logspace(-1, 5, 25)


def trailing_mean(x: np.ndarray, w: int) -> np.ndarray:
    """mean(x_{t-w+1..t}) for every t (NaN for t < w - 1)."""
    c = np.concatenate([[0.0], np.cumsum(x)])
    out = np.full(len(x), np.nan)
    out[w - 1 :] = (c[w:] - c[:-w]) / w
    return out


def har_features(x: np.ndarray) -> np.ndarray:
    """(n, 3) matrix of [x_t, weekly mean, monthly mean]; NaN rows before t = 21."""
    return np.column_stack([x, trailing_mean(x, 5), trailing_mean(x, 22)])


def lag_matrix(x: np.ndarray, n_lags: int) -> np.ndarray:
    """(n, n_lags) matrix whose row t is x_t, x_{t-1}, ..., x_{t-n_lags+1} (NaN-padded)."""
    n = len(x)
    out = np.full((n, n_lags), np.nan)
    for k in range(n_lags):
        out[k:, k] = x[: n - k]
    return out


def training_rows(n: int, T: int, h: int, first: int) -> np.ndarray:
    """Rows t usable for training at a refit on day T: features need t >= first and the
    target y_{t+h} must already be known, t + h <= T. This is the no-look-ahead rule."""
    return np.arange(first, T - h + 1)


@dataclass
class LinearFit:
    coef: np.ndarray
    intercept: float
    resid_var: float
    alpha: float = 0.0

    def predict(self, X: np.ndarray) -> np.ndarray:
        return X @ self.coef + self.intercept


def ols(X: np.ndarray, y: np.ndarray) -> LinearFit:
    A = np.column_stack([np.ones(len(X)), X])
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    resid = y - A @ beta
    return LinearFit(coef=beta[1:], intercept=float(beta[0]), resid_var=float(np.mean(resid**2)))


def ridge(X: np.ndarray, y: np.ndarray, alpha: float) -> LinearFit:
    """argmin ||y - b0 - X b||^2 + alpha ||b||^2 (intercept not penalised), via SVD of
    the centred design: b = V diag(s / (s^2 + alpha)) U^T (y - ybar)."""
    xm, ym = X.mean(0), y.mean()
    U, s, Vt = np.linalg.svd(X - xm, full_matrices=False)
    b = Vt.T @ ((s / (s**2 + alpha)) * (U.T @ (y - ym)))
    resid = y - ym - (X - xm) @ b
    return LinearFit(coef=b, intercept=float(ym - xm @ b), resid_var=float(np.mean(resid**2)), alpha=alpha)


def _ridge_path(X: np.ndarray, y: np.ndarray, alphas):
    """Ridge fits for many alphas from one SVD of the centred design."""
    xm, ym = X.mean(0), y.mean()
    U, s, Vt = np.linalg.svd(X - xm, full_matrices=False)
    uty = U.T @ (y - ym)
    for a in alphas:
        b = Vt.T @ ((s / (s**2 + a)) * uty)
        yield LinearFit(coef=b, intercept=float(ym - xm @ b), resid_var=np.nan, alpha=float(a))


def ridge_cv(X: np.ndarray, y: np.ndarray, alphas=RIDGE_ALPHAS, val_frac: float = 0.25, gap: int = 0) -> LinearFit:
    """Pick alpha on the last ``val_frac`` of the rows (time order kept, with a
    ``gap`` of rows dropped between train and validation so overlapping h-day
    targets cannot leak), then refit on all rows. The residual variance used for
    the lognormal correction is the validation (out-of-sample) one."""
    n = len(y)
    cut = int(n * (1 - val_frac))
    tr, va = slice(0, cut - gap), slice(cut, n)
    errs = [np.mean((y[va] - f.predict(X[va])) ** 2) for f in _ridge_path(X[tr], y[tr], alphas)]
    a = float(alphas[int(np.argmin(errs))])
    fit = ridge(X, y, a)
    fit.resid_var = float(min(errs))
    return fit
