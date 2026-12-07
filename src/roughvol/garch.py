"""GARCH(1,1) by Gaussian quasi-maximum likelihood, from scratch.

    r_t = sigma_t z_t,   sigma^2_t = omega + alpha r^2_{t-1} + beta sigma^2_{t-1}.

The recursion is started like the ``arch`` package does (so log-likelihoods can
be compared exactly in the tests): r^2_{-1} = sigma^2_{-1} = an exponentially
weighted average of the first 75 squared returns (weights 0.94^k).

h-step forecast: with persistence phi = alpha + beta and long-run variance
s2 = omega / (1 - phi), E[sigma^2_{t+h} | F_t] = s2 + phi^{h-1} (sigma^2_{t+1} - s2).
GARCH only sees daily returns, which is its handicap against models of RV.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.signal import lfilter


def backcast(r: np.ndarray) -> float:
    tau = min(75, len(r))
    w = 0.94 ** np.arange(tau)
    return float(np.sum(r[:tau] ** 2 * w / w.sum()))


def garch_variance(r: np.ndarray, omega: float, alpha: float, beta: float, bc: float | None = None) -> np.ndarray:
    """sigma^2_t for t = 0..n (the last entry is the one-step forecast for day n)."""
    r = np.asarray(r, dtype=float)
    bc = backcast(r) if bc is None else bc
    # sigma^2_t = omega + alpha r^2_{t-1} + beta sigma^2_{t-1}, with r_{-1}^2 = sigma^2_{-1} = bc
    drive = omega + alpha * np.concatenate([[bc], r**2])
    s2, _ = lfilter([1.0], [1.0, -beta], drive, zi=np.array([beta * bc]))
    return s2


def neg_loglik(params, r, bc) -> float:
    omega, alpha, beta = params
    s2 = garch_variance(r, omega, alpha, beta, bc)[:-1]
    return 0.5 * float(np.sum(np.log(2 * np.pi) + np.log(s2) + r**2 / s2))


@dataclass
class GarchFit:
    omega: float
    alpha: float
    beta: float
    loglik: float

    @property
    def persistence(self) -> float:
        return self.alpha + self.beta

    def forecast(self, r: np.ndarray, horizons=(1,)) -> dict:
        """For every t (forecast made at the end of day t, using r_0..r_t):
        {h: E[sigma^2_{t+h} | F_t]} as arrays of length len(r)."""
        s2_next = garch_variance(r, self.omega, self.alpha, self.beta)[1:]
        phi = self.persistence
        lr = self.omega / (1 - phi)
        return {h: lr + phi ** (h - 1) * (s2_next - lr) for h in horizons}


def fit_garch(r: np.ndarray) -> GarchFit:
    """QMLE with SLSQP under omega > 0, alpha, beta >= 0, alpha + beta < 1.

    Returns are rescaled to unit variance for the optimiser (omega scales back by
    the variance; alpha and beta are scale-free).
    """
    r = np.asarray(r, dtype=float)
    scale = np.std(r)
    x = r / scale
    bc = backcast(x)
    best = None
    for a0, b0 in ((0.05, 0.9), (0.1, 0.8), (0.03, 0.96), (0.2, 0.7)):
        x0 = np.array([np.var(x) * (1 - a0 - b0), a0, b0])
        res = minimize(
            neg_loglik, x0, args=(x, bc), method="SLSQP",
            bounds=[(1e-8, 10.0), (0.0, 1.0), (0.0, 1.0)],
            constraints=[{"type": "ineq", "fun": lambda p: 0.99999 - p[1] - p[2]}],
            options={"ftol": 1e-12, "maxiter": 500},
        )
        if best is None or res.fun < best.fun:
            best = res
    omega, alpha, beta = best.x
    # log-likelihood on the original scale: each term shifts by log(scale^2)
    ll = -best.fun - len(r) * np.log(scale)
    return GarchFit(omega=float(omega * scale**2), alpha=float(alpha), beta=float(beta), loglik=float(ll))
