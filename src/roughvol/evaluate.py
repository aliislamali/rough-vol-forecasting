"""Loss functions for variance forecasts and the Diebold-Mariano test.

Both losses below are "robust" in the sense of Patton (2011): if the target is a
noisy but conditionally unbiased proxy of the true variance (RV for IV), the
*ranking* of two forecasts by expected loss is the same as with the true
variance. That is what allows us to evaluate on RV at all. In the simulation we
also know IV, so the tests and the README check this claim directly.

* MSE:   (target - F)^2
* QLIKE: target / F - log(target / F) - 1  (>= 0, = 0 iff F = target; it is the
  Gaussian negative log-likelihood up to constants, penalises under-prediction
  of variance more than over-prediction, and is scale-free).
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm


def qlike(target, F) -> np.ndarray:
    ratio = np.asarray(target) / np.asarray(F)
    return ratio - np.log(ratio) - 1.0


def mse(target, F) -> np.ndarray:
    return (np.asarray(target) - np.asarray(F)) ** 2


def newey_west_var(d: np.ndarray, lags: int) -> float:
    """Long-run variance of the mean of d with Bartlett weights 1 - j/(lags+1)."""
    d = np.asarray(d, dtype=float) - np.mean(d)
    n = len(d)
    lrv = np.dot(d, d) / n
    for j in range(1, lags + 1):
        lrv += 2 * (1 - j / (lags + 1)) * np.dot(d[j:], d[:-j]) / n
    return lrv / n


def default_lags(n: int, h: int) -> int:
    """h - 1 lags for the overlap of h-step forecast errors, plus the usual
    Newey-West rule floor(4 (n/100)^{2/9}) for ordinary serial correlation."""
    return h - 1 + int(np.floor(4 * (n / 100) ** (2 / 9)))


def diebold_mariano(loss_a, loss_b, h: int = 1, lags: int | None = None):
    """DM test of equal expected loss. d = loss_a - loss_b; returns (stat, two-sided p).
    A negative statistic means model a has the smaller loss."""
    d = np.asarray(loss_a) - np.asarray(loss_b)
    lags = default_lags(len(d), h) if lags is None else lags
    stat = np.mean(d) / np.sqrt(newey_west_var(d, lags))
    return float(stat), float(2 * norm.sf(abs(stat)))
