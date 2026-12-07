"""The rough-volatility forecast of Gatheral, Jaisson and Rosenbaum (2018).

For fBm, the best prediction of W^H at time t + D given its whole past is a
weighted average of past values (Nuzman and Poor, 2000):

    E[W^H_{t+D} | F_t] = (cos(H pi) / pi) D^{H+1/2} int_0^inf W^H_{t-u} / ((u + D) u^{H+1/2}) du.

The weights k_D(u) = (cos(H pi)/pi) D^{H+1/2} / ((u + D) u^{H+1/2}) integrate to 1
(substitute u = D x and use int_0^inf x^{a-1}/(1+x) dx = pi / sin(a pi) with
a = 1/2 - H). For H = 1/2 they collapse onto u = 0 (random walk: tomorrow's best
guess is today); for H < 1/2 they decay like a power law, so the forecast
remembers the distant past. The prediction error has variance

    Var[W^H_{t+D} | F_t] = c_H D^{2H},   c_H = Gamma(3/2 - H) / (Gamma(H + 1/2) Gamma(2 - 2H)),

so, for y = log sigma^2 = nu_y W^H + const, E[sigma^2_{t+D} | F_t] =
exp(E[y_{t+D} | F_t] + c_H nu_y^2 D^{2H} / 2) (lognormal mean). Both formulas are
checked in the tests against exact Gaussian conditioning on a fine grid.

With daily data y_{t-k} (k = 0, 1, ...), day t-k covers the lag interval
u in [k, k+1) back from the end of day t, so it gets the weight of that cell,
w_k proportional to int_k^{k+1} k_D(u) du, truncated at n_lags and renormalised
to sum to 1.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.special import gamma

_GL_X, _GL_W = np.polynomial.legendre.leggauss(16)


def c_H(H: float) -> float:
    """Constant of the conditional variance c_H D^{2H} (equals 1 for H = 1/2)."""
    return gamma(1.5 - H) / (gamma(H + 0.5) * gamma(2 - 2 * H))


def kernel(u, H: float, D: float) -> np.ndarray:
    """The continuous prediction kernel k_D(u) (integrates to 1 over u > 0)."""
    u = np.asarray(u, dtype=float)
    return np.cos(H * np.pi) / np.pi * D ** (H + 0.5) / ((u + D) * u ** (H + 0.5))


def _cell_integrals(H: float, D: float, n_lags: int) -> np.ndarray:
    """int_k^{k+1} u^{-(H+1/2)} / (u + D) du for k = 0..n_lags-1 by Gauss-Legendre.

    The first cell has an integrable singularity at 0; the substitution u = s^p,
    p = 1 / (1/2 - H), turns it into int_0^1 p / (s^p + D) ds, which is smooth.
    """
    s = 0.5 * (_GL_X + 1)                      # nodes on [0, 1]
    w = 0.5 * _GL_W
    p = 1.0 / (0.5 - H)
    first = np.sum(w * p / (s**p + D))
    k = np.arange(1, n_lags)[:, None] + s[None, :]
    rest = np.sum(w[None, :] * k ** (-(H + 0.5)) / (k + D), axis=1)
    return np.concatenate([[first], rest])


@lru_cache(maxsize=4096)
def _weights_cached(H: float, D: float, n_lags: int) -> np.ndarray:
    c = _cell_integrals(H, D, n_lags)
    return c / c.sum()


def rough_weights(H: float, D: float = 1.0, n_lags: int = 500) -> np.ndarray:
    """Normalised daily weights w_0..w_{n_lags-1} (w_0 is today). Needs 0 < H < 1/2."""
    if not 0.0 < H < 0.5:
        raise ValueError("the rough predictor needs 0 < H < 1/2")
    return _weights_cached(round(float(H), 4), float(D), int(n_lags)).copy()


def rough_predict(y: np.ndarray, H: float, D: float, n_lags: int = 500) -> np.ndarray:
    """Forecast of y_{t+D} made at every t: sum_k w_k y_{t-k}.

    Returns an array the length of y; entry t uses y_0..y_t only. Early entries
    with fewer than n_lags past values use the available weights, renormalised.
    """
    y = np.asarray(y, dtype=float)
    w = rough_weights(H, D, n_lags)
    num = np.convolve(y, w)[: len(y)]
    den = np.cumsum(w)[np.minimum(np.arange(len(y)), n_lags - 1)]
    return num / den
