"""Fractional Brownian motion: covariances and two exact samplers.

Fractional Brownian motion W^H is the Gaussian process with W^H_0 = 0 and

    E[W^H_t W^H_s] = 0.5 (|t|^{2H} + |s|^{2H} - |t - s|^{2H}),   0 < H < 1.

Its increments on a grid of step 1 ("fractional Gaussian noise", fGn) are
stationary with autocovariance

    gamma(k) = 0.5 (|k + 1|^{2H} - 2|k|^{2H} + |k - 1|^{2H}).

H = 1/2 is ordinary Brownian motion (independent increments). H < 1/2 gives
negatively correlated increments: paths that are *rougher* than Brownian motion.

Two samplers are provided:

* ``fgn_cholesky``: factor the n x n Toeplitz covariance, O(n^3). Simple and
  obviously correct, used as the reference in the tests.
* ``fgn_davies_harte``: embed the Toeplitz matrix in a circulant matrix, which the
  FFT diagonalises, O(n log n). Exact (not an approximation) whenever the
  circulant eigenvalues are non-negative, which holds for fGn for every H.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import cholesky, toeplitz


def fgn_autocov(k, H: float) -> np.ndarray:
    """Autocovariance of unit-step fractional Gaussian noise at integer lags k."""
    k = np.abs(np.asarray(k, dtype=float))
    h2 = 2.0 * H
    return 0.5 * (np.abs(k + 1) ** h2 - 2 * k**h2 + np.abs(k - 1) ** h2)


def fgn_cholesky(n: int, H: float, rng: np.random.Generator, size: int | None = None) -> np.ndarray:
    """n fGn increments (unit step) by Cholesky factorisation. Reference sampler."""
    L = cholesky(toeplitz(fgn_autocov(np.arange(n), H)), lower=True)
    z = rng.standard_normal((n,) if size is None else (size, n))
    return z @ L.T


def circulant_eigenvalues(n: int, H: float) -> np.ndarray:
    """Eigenvalues of the 2n x 2n circulant matrix whose first row is
    (gamma(0), ..., gamma(n-1), gamma(n), gamma(n-1), ..., gamma(1))."""
    g = fgn_autocov(np.arange(n + 1), H)
    row = np.concatenate([g, g[-2:0:-1]])  # length 2n
    lam = np.fft.fft(row).real
    return lam


def fgn_from_normals(z1: np.ndarray, z2: np.ndarray, H: float) -> np.ndarray:
    """Davies-Harte map from 2 x (2n) independent N(0,1) draws to n fGn increments.

    With lam the circulant eigenvalues and m = 2n, set
    Y = FFT( sqrt(lam / m) * (z1 + i z2) ).  Then E[Y_j conj(Y_l)] = 2 c_{j-l} and
    E[Y_j Y_l] = 0, so Re(Y) has covariance exactly c (the circulant row), whose
    top-left n x n block is the fGn Toeplitz matrix. Written as a function of the
    normals so the tests can check the covariance of this *linear* map exactly.
    """
    z1 = np.asarray(z1, dtype=float)
    m = z1.shape[-1]
    n = m // 2
    lam = circulant_eigenvalues(n, H)
    if lam.min() < -1e-10 * lam.max():
        raise ValueError("circulant embedding is not positive semi-definite")
    lam = np.clip(lam, 0.0, None)
    w = np.sqrt(lam / m) * (z1 + 1j * np.asarray(z2, dtype=float))
    return np.fft.fft(w, axis=-1).real[..., :n]


def fgn_davies_harte(n: int, H: float, rng: np.random.Generator, size: int | None = None) -> np.ndarray:
    """n fGn increments (unit step) by circulant embedding, O(n log n)."""
    shape = (2 * n,) if size is None else (size, 2 * n)
    return fgn_from_normals(rng.standard_normal(shape), rng.standard_normal(shape), H)


def fbm(n: int, H: float, dt: float, rng: np.random.Generator) -> np.ndarray:
    """fBm on the grid 0, dt, ..., n dt (length n + 1). Uses self-similarity:
    increments of W^H on step dt are dt^H times unit-step fGn."""
    inc = fgn_davies_harte(n, H, rng) * dt**H
    return np.concatenate([[0.0], np.cumsum(inc)])
