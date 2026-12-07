"""roughvol: rough volatility from first principles.

fBm simulation, Hurst-exponent estimation from realized variance, and
walk-forward forecasting with the rough (fBm) predictor, HAR, GARCH, ridge
regression on lags and a small LSTM, all on synthetic markets where the true
volatility is known.
"""

from .evaluate import diebold_mariano, mse, qlike
from .fbm import fbm, fgn_autocov, fgn_cholesky, fgn_davies_harte
from .forecast import HORIZONS, MODELS, walk_forward
from .garch import GarchFit, fit_garch
from .hurst import averaged_variogram_shape, hurst_corrected, hurst_naive, variogram, zeta
from .lstm import LSTM
from .models import har_features, lag_matrix, ols, ridge, ridge_cv
from .rough import c_H, kernel, rough_predict, rough_weights
from .simulate import Market, VolModel, simulate_market

__version__ = "0.1.0"

__all__ = [
    "LSTM", "HORIZONS", "MODELS", "GarchFit", "Market", "VolModel", "averaged_variogram_shape", "c_H",
    "diebold_mariano", "fbm", "fgn_autocov", "fgn_cholesky", "fgn_davies_harte", "fit_garch", "har_features",
    "hurst_corrected", "hurst_naive", "kernel", "lag_matrix", "mse", "ols", "qlike", "ridge", "ridge_cv",
    "rough_predict", "rough_weights", "simulate_market", "variogram", "walk_forward", "zeta",
]
