"""Walk-forward forecasting of realized variance with every model.

At a refit day T each model is (re)estimated on data up to and including day T
(targets y_{t+h} with t + h <= T only), then used for the forecasts made on
days T, T+1, ..., until the next refit. A forecast made on day t for day t + h
uses data up to day t only. The tests check this by changing the data after
day t and verifying the forecast made on day t does not move.

Models (all output a forecast F of RV_{t+h}, i.e. of E[IV_{t+h} | F_t]):

    RW                  F = RV_t
    HAR                 Corsi's HAR on RV levels (OLS)
    log-HAR             HAR on log RV, exp(yhat + s^2/2)
    GARCH(1,1)          daily returns only, QMLE
    Rough (naive H)     rough kernel with H from the naive log-log variogram slope
    Rough (corrected H) rough kernel with H from the integration+noise corrected fit
    Rough (fitted H)    rough kernel with the H that minimises in-sample forecast error
                        (a grid search; the "forecaster's H", not the statistician's)
    Rough (true H)      rough kernel with the simulation's true H (rough markets only)
    Ridge (100 lags)    ridge regression of y_{t+h} on y_t..y_{t-99}
    LSTM                numpy LSTM on the last 60 days of y, one per horizon
                        (average of 2 networks)
"""

from __future__ import annotations

import numpy as np

from .garch import fit_garch
from .hurst import hurst_corrected, hurst_naive
from .lstm import LSTM
from .models import har_features, lag_matrix, ols, ridge_cv, training_rows
from .rough import rough_predict
from .simulate import Market

HORIZONS = (1, 5, 20)
MODELS = (
    "RW", "HAR", "log-HAR", "GARCH(1,1)", "Rough (naive H)", "Rough (corrected H)",
    "Rough (fitted H)", "Rough (true H)", "Ridge (100 lags)", "LSTM",
)
H_GRID_FIT = np.round(np.arange(0.02, 0.49, 0.02), 2)
ROUGH_LAGS = 500
RIDGE_LAGS = 100
LSTM_WINDOW = 60
LSTM_ENSEMBLE = 2
H_CLIP = (0.01, 0.49)


def _lognormal_level(yhat, s2):
    return np.exp(yhat + 0.5 * s2)


def _rough_block(y, H, h, T, warm=100):
    """Rough-kernel log forecasts for every t (uses y_0..y_t) and the in-sample
    residual variance over training rows t + h <= T."""
    pred = rough_predict(y, float(np.clip(H, *H_CLIP)), h, ROUGH_LAGS)
    rows = training_rows(len(y), T, h, warm)
    s2 = float(np.mean((y[rows + h] - pred[rows]) ** 2))
    return pred, s2


def _fitted_H(y, h, T, warm=100):
    """H on a grid that minimises the in-sample squared error of the rough forecast."""
    rows = training_rows(len(y), T, h, warm)
    errs = [np.mean((y[rows + h] - rough_predict(y, H, h, ROUGH_LAGS)[rows]) ** 2) for H in H_GRID_FIT]
    return float(H_GRID_FIT[int(np.argmin(errs))])


def _lstm_fit_predict(y, T, horizons, seed, hidden=8, window=LSTM_WINDOW, n_nets=LSTM_ENSEMBLE):
    """Train on windows ending at t with t + h <= T (the last 20% of them, after a
    gap of h, for early stopping); return log forecasts for all t >= window - 1
    and the validation residual variance, per horizon.

    Design choices, each found necessary on the simulated data:
    * Each window is centred on its own mean and the network predicts the
      deviation of y_{t+h} from it. Without this the LSTM fails whenever the
      volatility level wanders outside the training range (long memory makes
      that common): tanh units saturate and cannot extrapolate, whereas HAR and
      the rough kernel are linear with weights summing to about 1.
    * A second input channel carries the window's mean relative to the training
      mean, so the network can still learn mean reversion of the level.
    * One network per horizon: with a shared head, early stopping is driven by the
      20-day horizon (mostly noise) and the 1-day forecast is badly under-trained.
    * The forecast is the average of ``n_nets`` networks with different random
      initialisations (a small ensemble: single small LSTMs are noisy).
    """
    mu, sd = y[: T + 1].mean(), y[: T + 1].std()
    ends = np.arange(window - 1, len(y))
    win = np.lib.stride_tricks.sliding_window_view(y, window)      # row j is the window ending at t = j + window - 1
    level = win.mean(axis=1)                                       # each window's own mean
    Xall = np.stack([(win - level[:, None]) / sd, np.repeat(((level - mu) / sd)[:, None], window, axis=1)], axis=-1)
    out, s2 = {}, {}
    for h in horizons:
        tr_ends = np.arange(window - 1, T - h + 1)
        j = tr_ends - (window - 1)
        Y = ((y[tr_ends + h] - level[j]) / sd)[:, None]
        X = Xall[j]
        cut = int(0.8 * len(X))
        nets = [
            LSTM(2, hidden, 1, seed=seed + 7 * k + h).fit(
                X[: cut - h], Y[: cut - h], X[cut:], Y[cut:], epochs=300, batch=64, lr=1e-2, patience=20, seed=seed + k
            )
            for k in range(n_nets)
        ]
        val_res = np.mean([net.predict(X[cut:]) for net in nets], axis=0) - Y[cut:]
        s2[h] = float(np.mean(val_res**2)) * sd**2
        full = np.full(len(y), np.nan)
        full[ends] = level + sd * np.mean([net.predict(Xall) for net in nets], axis=0)[:, 0]
        out[h] = full
    return out, s2


def walk_forward(
    mk: Market,
    horizons=HORIZONS,
    start: int = 1000,
    refit_every: int = 50,
    lstm_every: int = 500,
    models=MODELS,
    seed: int = 0,
):
    """Run every model walk-forward. Returns (forecasts, info) where
    forecasts[model][h] is an array F_t (NaN outside the test period) and info
    holds the estimated H path and the last ridge coefficients."""
    y = np.log(mk.rv)
    n = len(y)
    true_H = mk.model.true_H if mk.model.kind == "rough" else None
    models = [m for m in models if not (m == "Rough (true H)" and true_H is None)]
    F = {m: {h: np.full(n, np.nan) for h in horizons} for m in models}
    info = {"refit_days": [], "H_naive": [], "H_corrected": [], "H_fitted": {h: [] for h in horizons},
            "ridge_coef": {}, "garch": []}

    Xh_lvl, Xh_log = har_features(mk.rv), har_features(y)
    Xlag = lag_matrix(y, RIDGE_LAGS)
    lstm_out = None
    for T in range(start, n, refit_every):
        blk = np.arange(T, min(T + refit_every, n))
        info["refit_days"].append(T)
        if "RW" in F:
            for h in horizons:
                F["RW"][h][blk] = mk.rv[blk]
        for h in horizons:
            if "HAR" in F:
                rows = training_rows(n, T, h, 21)
                f = ols(Xh_lvl[rows], mk.rv[rows + h])
                floor = mk.rv[: T + 1].min()
                F["HAR"][h][blk] = np.maximum(f.predict(Xh_lvl[blk]), floor)
            if "log-HAR" in F:
                rows = training_rows(n, T, h, 21)
                f = ols(Xh_log[rows], y[rows + h])
                F["log-HAR"][h][blk] = _lognormal_level(f.predict(Xh_log[blk]), f.resid_var)
            if "Ridge (100 lags)" in F:
                rows = training_rows(n, T, h, RIDGE_LAGS - 1)
                f = ridge_cv(Xlag[rows], y[rows + h], gap=h)
                F["Ridge (100 lags)"][h][blk] = _lognormal_level(f.predict(Xlag[blk]), f.resid_var)
                info["ridge_coef"][h] = f.coef
        if "GARCH(1,1)" in F:
            g = fit_garch(mk.ret[: T + 1])
            info["garch"].append((g.omega, g.alpha, g.beta))
            fc = g.forecast(mk.ret, horizons)
            for h in horizons:
                F["GARCH(1,1)"][h][blk] = fc[h][blk]
        Hs = {}
        if "Rough (naive H)" in F or "Rough (corrected H)" in F:
            Hs["Rough (naive H)"] = hurst_naive(y[: T + 1]).H
            Hs["Rough (corrected H)"] = hurst_corrected(y[: T + 1]).H
            info["H_naive"].append(Hs["Rough (naive H)"])
            info["H_corrected"].append(Hs["Rough (corrected H)"])
        if true_H is not None:
            Hs["Rough (true H)"] = true_H
        for name, H in Hs.items():
            if name in F:
                for h in horizons:
                    pred, s2 = _rough_block(y, H, h, T)
                    F[name][h][blk] = _lognormal_level(pred[blk], s2)
        if "Rough (fitted H)" in F:
            for h in horizons:
                H = _fitted_H(y, h, T)
                info["H_fitted"][h].append(H)
                pred, s2 = _rough_block(y, H, h, T)
                F["Rough (fitted H)"][h][blk] = _lognormal_level(pred[blk], s2)
        if "LSTM" in F:
            if lstm_out is None or (T - start) % lstm_every == 0:
                lstm_out = _lstm_fit_predict(y, T, horizons, seed=seed + T)
            pred, s2 = lstm_out
            for h in horizons:
                F["LSTM"][h][blk] = _lognormal_level(pred[h][blk], s2[h])
    return F, info
