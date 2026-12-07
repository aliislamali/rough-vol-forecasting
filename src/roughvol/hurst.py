"""Estimating the Hurst exponent from a time series of log-volatility.

The idea (Gatheral, Jaisson and Rosenbaum, 2018). If y_t = log sigma^2_t behaves
like nu_y W^H_t on the scales we look at, then for every q > 0

    m(q, D) := E |y_{t+D} - y_t|^q = K_q nu_y^q D^{qH}.

So on a log-log plot, log m(q, D) against log D is a straight line with slope
zeta_q = q H. Estimate m(q, D) by the sample mean over t, regress, divide the
slope by q. Doing it for several q and checking that zeta_q is linear in q
("monofractal" scaling) is a useful sanity check on the model.

The catch: we never see sigma^2_t. We see y_t = log RV_t, which differs from
the spot log-variance in two ways, and both act (almost exactly) as a constant
shift of the q = 2 variogram:

* RV is a noisy estimate of IV: y_t = log IV_t + e_t with Var(e) about 2/M for M
  intraday returns. Independent noise adds 2 Var(e) at every lag D >= 1. That
  flattens the log-log line and biases a naive H *down* (looks rougher).
* IV is an *average* of spot variance over the day. Averaging removes the
  within-day variation and lowers the variogram by about nu^2 2/((2H+1)(2H+2)) at
  every lag (see ``averaged_variogram_shape``). That steepens the line and biases
  a naive H *up* (looks smoother).

So m(2, D) = nu^2 g_H(D) + 2 Var(e), with g_H the exact averaged shape.
``hurst_corrected`` fits this curve directly; the naive regression cannot
represent a constant and gets the wrong slope.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

DEFAULT_LAGS = np.arange(1, 31)


def variogram(y, lags=DEFAULT_LAGS, q: float = 2.0) -> np.ndarray:
    """Empirical m(q, D) = mean_t |y_{t+D} - y_t|^q for each lag D."""
    y = np.asarray(y, dtype=float)
    return np.array([np.mean(np.abs(y[d:] - y[:-d]) ** q) for d in lags])


@dataclass
class HurstFit:
    H: float
    nu: float           # scale nu_y of y (for y = log variance; log-vol scale is nu / 2)
    noise_var: float    # estimated Var(e) of the measurement noise (0 for the naive fit)
    lags: np.ndarray
    m2: np.ndarray      # the empirical q = 2 variogram used


def hurst_naive(y, lags=DEFAULT_LAGS, q: float = 2.0) -> HurstFit:
    """OLS of log m(q, D) on log D; H = slope / q, nu from the intercept."""
    lags = np.asarray(lags)
    m = variogram(y, lags, q)
    slope, intercept = np.polyfit(np.log(lags), np.log(m), 1)
    # m(q, D) = K_q nu^q D^{qH} with K_q = E|Z|^q for Z ~ N(0,1)
    from scipy.special import gamma

    Kq = 2 ** (q / 2) * gamma((q + 1) / 2) / np.sqrt(np.pi)
    nu = (np.exp(intercept) / Kq) ** (1 / q)
    return HurstFit(H=slope / q, nu=float(nu), noise_var=0.0, lags=lags, m2=variogram(y, lags, 2.0))


def zeta(y, qs=(0.5, 1.0, 1.5, 2.0, 3.0), lags=DEFAULT_LAGS) -> np.ndarray:
    """Scaling exponents zeta_q (slope of log m(q, D) on log D) for each q."""
    lx = np.log(np.asarray(lags))
    return np.array([np.polyfit(lx, np.log(variogram(y, lags, q)), 1)[0] for q in qs])


def averaged_variogram_shape(lags, H: float) -> np.ndarray:
    """g_H(D) such that, for Y = nu W^H and its daily averages Ybar_t = int_0^1 Y_{t+s} ds,

        E (Ybar_{t+D} - Ybar_t)^2 = nu^2 g_H(D),
        g_H(D) = [(D+1)^{2H+2} - 2 D^{2H+2} + (D-1)^{2H+2} - 2] / ((2H+1)(2H+2)),   D >= 1.

    Derivation: write E(A - B)^2 = E[int int (Y_a - Y_b)^2] - E[int int (Y_a - Y_a')^2] / 2
    - (same for B) / 2, with E(Y_a - Y_b)^2 = nu^2 |a - b|^{2H}, and integrate
    |x|^{2H} over the unit square (gives 2 / ((2H+1)(2H+2))) and over the square
    shifted by D. For H = 1/2 this is D - 1/3, the classical result for averaged
    Brownian motion. For large D, g_H(D) = D^{2H} - 2 / ((2H+1)(2H+2)) + O(D^{2H-2}):
    daily averaging shifts the whole variogram *down* by a constant (the variance
    lost inside each day; 0.76 nu^2 for H = 0.1), the mirror image of measurement
    noise, which shifts it *up*. A downward shift steepens the log-log slope, so on
    its own averaging biases a naive H *upwards*.
    """
    D = np.asarray(lags, dtype=float)
    p = 2 * H + 2
    return ((D + 1) ** p - 2 * D**p + np.abs(D - 1) ** p - 2) / ((2 * H + 1) * (2 * H + 2))


def hurst_corrected(y, lags=DEFAULT_LAGS, integrated: bool = True) -> HurstFit:
    """Fit m(2, D) = nu^2 g(D) + 2 s2 on the log scale, where g(D) = D^{2H} for a
    point-in-time (spot) series, or g = g_H, the daily-average shape, when the
    series is a daily integrated quantity such as log RV (``integrated=True``).

    The free constant 2 s2 >= 0 absorbs independent measurement noise (the error
    of RV as an estimate of IV). Parameters (H, log nu^2, log s2), H in (0.001, 0.999).
    Fitting on the log scale weights lags like the naive regression.
    """
    lags = np.asarray(lags, dtype=float)
    m2 = variogram(y, lags.astype(int), 2.0)
    shape = averaged_variogram_shape if integrated else (lambda D, H: D ** (2 * H))

    def resid(p):
        H, lnu2, ls2 = p
        return np.log(np.exp(lnu2) * shape(lags, H) + 2 * np.exp(ls2)) - np.log(m2)

    best = None
    for H0 in (0.05, 0.2, 0.5):  # several starts: the problem is mildly non-convex
        for frac in (1e-3, 0.3):
            s0 = frac * m2[0] / 2
            x0 = [H0, np.log(max(m2[0] - 2 * s0, 1e-8) / shape(lags[:1], H0)[0]), np.log(s0)]
            sol = least_squares(resid, x0, bounds=([0.001, -30, -30], [0.999, 10, 10]))
            if best is None or sol.cost < best.cost:
                best = sol
    H, lnu2, ls2 = best.x
    return HurstFit(H=float(H), nu=float(np.exp(lnu2 / 2)), noise_var=float(np.exp(ls2)), lags=lags.astype(int), m2=m2)
