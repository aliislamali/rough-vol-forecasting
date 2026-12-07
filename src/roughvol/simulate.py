"""Synthetic markets with a known volatility process.

Time is measured in trading days. Each day is split into ``M`` intraday steps
(78 five-minute bars by default). Log-volatility X_t = log sigma_t follows one of
three models, all with the same long-run mean ``m`` and a similar long-run spread:

* ``rough``       fractional Ornstein-Uhlenbeck driven by fBm with Hurst H < 1/2
                  (the rough fractional stochastic volatility model, RFSV, of
                  Gatheral, Jaisson and Rosenbaum):
                      dX = -alpha (X - m) dt + nu dW^H,
                  with a very slow mean reversion (1/alpha = 500 days), so on
                  scales of days to months X behaves like nu W^H.
* ``ou``          the same with H = 1/2: a classical Markov log-OU model, with a
                  23-day half-life. Not rough.
* ``two_factor``  a sum of a fast (1.4-day half-life) and a slow (69-day) Markov
                  OU factor. Every component is smooth in the H = 1/2 sense, but
                  the mix of time scales can *mimic* roughness on daily data.

The fine-grid recursion is the exponential-Euler scheme
X_{k+1} = m + e^{-alpha dt}(X_k - m) + nu dW_k with exact (fBm or Brownian)
increments dW_k.

Given the spot variance v = exp(2X) on the fine grid, intraday returns are
r_{t,i} = sqrt(v_{t,i} dt) z_{t,i} with z i.i.d. N(0,1), so for each day t:

* IV_t = sum_i v_{t,i} dt   integrated variance: the quantity we want to forecast;
* RV_t = sum_i r_{t,i}^2    realized variance: what we observe. E[RV_t | IV_t] = IV_t,
  but RV_t is a noisy estimate with relative error of order sqrt(2/M);
* r_t  = sum_i r_{t,i}      the daily close-to-close return (all GARCH gets to see).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .fbm import fgn_davies_harte


@dataclass(frozen=True)
class VolModel:
    kind: str = "rough"          # "rough" | "ou" | "two_factor"
    H: float = 0.1               # Hurst exponent of the driving noise (rough kind)
    nu: float = 0.3              # vol-of-log-vol: sd of a 1-day increment of X (rough kind)
    alpha: float = 0.002         # mean-reversion speed per day (rough kind)
    m: float = np.log(0.01)      # long-run mean of log sigma (1% daily vol, about 16% a year)
    ou_alpha: float = 0.03       # Markov log-OU (kind "ou")
    ou_var: float = 0.14         # its stationary variance of X
    fast_alpha: float = 0.5      # two-factor model: fast factor
    fast_var: float = 0.04
    slow_alpha: float = 0.01     # two-factor model: slow factor
    slow_var: float = 0.12

    @property
    def true_H(self) -> float:
        """Hurst exponent of the model (1/2 for the Markov models)."""
        return self.H if self.kind == "rough" else 0.5

    def stationary_var(self) -> float:
        """Stationary variance of X = log sigma.

        Rough: Var = nu^2 Gamma(1 + 2H) / (2 alpha^{2H}) (fractional OU; Cheridito,
        Kawaguchi and Maejima 2003). OU: ou_var. Two-factor: fast_var + slow_var.
        """
        from scipy.special import gamma

        if self.kind == "rough":
            return self.nu**2 * gamma(1 + 2 * self.H) / (2 * self.alpha ** (2 * self.H))
        if self.kind == "ou":
            return self.ou_var
        return self.fast_var + self.slow_var


@dataclass
class Market:
    """Daily data of one simulated market (arrays of length n_days)."""

    model: VolModel
    M: int
    rv: np.ndarray            # realized variance from M intraday returns
    iv: np.ndarray            # true integrated variance
    ret: np.ndarray           # daily return
    spot_logvar: np.ndarray   # log spot variance 2 X at the close
    rv_coarse: dict           # {k: realized variance from M/k coarser returns}


def _ar1_filter(eps: np.ndarray, a: float, x0: float) -> np.ndarray:
    """x_{k+1} = a x_k + eps_k, vectorised with scipy's IIR filter."""
    from scipy.signal import lfilter

    y, _ = lfilter([1.0], [1.0, -a], eps, zi=np.array([a * x0]))
    return np.concatenate([[x0], y])


def simulate_log_vol(model: VolModel, n_steps: int, dt: float, rng: np.random.Generator) -> np.ndarray:
    """Zero-mean part of X on the fine grid, length n_steps + 1, started at 0
    (rough) or from the stationary law (Markov kinds)."""
    if model.kind == "rough":
        dW = fgn_davies_harte(n_steps, model.H, rng) * dt**model.H
        return _ar1_filter(model.nu * dW, np.exp(-model.alpha * dt), 0.0)
    if model.kind == "ou":
        a = np.exp(-model.ou_alpha * dt)
        x0 = rng.standard_normal() * np.sqrt(model.ou_var)
        return _ar1_filter(rng.standard_normal(n_steps) * np.sqrt(model.ou_var * (1 - a * a)), a, x0)
    if model.kind == "two_factor":
        out = np.zeros(n_steps + 1)
        for al, var in ((model.fast_alpha, model.fast_var), (model.slow_alpha, model.slow_var)):
            a = np.exp(-al * dt)
            x0 = rng.standard_normal() * np.sqrt(var)
            out += _ar1_filter(rng.standard_normal(n_steps) * np.sqrt(var * (1 - a * a)), a, x0)
        return out
    raise ValueError(f"unknown model kind {model.kind!r}")


def simulate_market(
    model: VolModel,
    n_days: int = 2500,
    M: int = 78,
    burn_in: int = 1500,
    seed: int = 0,
    coarse: tuple = (6,),
) -> Market:
    """Simulate ``n_days`` of daily data (after a burn-in that is thrown away).

    ``coarse=(6,)`` also returns RV from 30-minute returns (every 6th 5-minute bar),
    for the study of how sampling frequency biases Hurst estimates.
    """
    rng = np.random.default_rng(seed)
    total = n_days + burn_in
    dt = 1.0 / M
    x = model.m + simulate_log_vol(model, total * M, dt, rng)
    v = np.exp(2.0 * x[:-1]).reshape(total, M)          # variance at the start of each bar
    z = rng.standard_normal((total, M))
    r = np.sqrt(v * dt) * z
    keep = slice(burn_in, total)
    rv_coarse = {}
    for k in coarse:
        rk = r.reshape(total, M // k, k).sum(-1)
        rv_coarse[k] = (rk**2).sum(-1)[keep]
    close = 2.0 * x[M::M]                                # log variance at each day's close
    return Market(
        model=model,
        M=M,
        rv=(r**2).sum(-1)[keep],
        iv=(v * dt).sum(-1)[keep],
        ret=r.sum(-1)[keep],
        spot_logvar=close[keep],
        rv_coarse=rv_coarse,
    )
