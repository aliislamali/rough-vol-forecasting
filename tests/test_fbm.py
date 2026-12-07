import numpy as np
import pytest
from scipy.linalg import toeplitz

from roughvol.fbm import circulant_eigenvalues, fbm, fgn_autocov, fgn_cholesky, fgn_davies_harte, fgn_from_normals


def test_autocov_basic_facts():
    assert np.allclose(fgn_autocov(np.arange(5), 0.5), [1, 0, 0, 0, 0])   # Brownian increments are independent
    assert fgn_autocov(0, 0.1) == pytest.approx(1.0)
    assert np.all(fgn_autocov(np.arange(1, 50), 0.1) < 0)                   # rough: negatively correlated increments
    assert np.all(fgn_autocov(np.arange(1, 50), 0.8) > 0)                   # smooth: positively correlated
    # long-range decay gamma(k) ~ H(2H-1) k^{2H-2}
    H, k = 0.3, 1e4
    assert fgn_autocov(k, H) == pytest.approx(H * (2 * H - 1) * k ** (2 * H - 2), rel=1e-4)


@pytest.mark.parametrize("H", [0.02, 0.1, 0.3, 0.5, 0.7, 0.95])
@pytest.mark.parametrize("n", [3, 100, 4097, 100_000])
def test_circulant_embedding_is_psd(H, n):
    lam = circulant_eigenvalues(n, H)
    assert lam.min() > -1e-9 * lam.max()


@pytest.mark.parametrize("H", [0.05, 0.13, 0.5, 0.8])
def test_davies_harte_covariance_is_exact(H):
    """The Davies-Harte output is a linear map of the input normals; build that map
    column by column and check its covariance A A^T + B B^T equals the fGn Toeplitz
    matrix to machine precision (an exact check, no Monte Carlo)."""
    n = 9
    m = 2 * n
    A = np.array([fgn_from_normals(e, np.zeros(m), H) for e in np.eye(m)]).T
    B = np.array([fgn_from_normals(np.zeros(m), e, H) for e in np.eye(m)]).T
    C = A @ A.T + B @ B.T
    assert np.abs(C - toeplitz(fgn_autocov(np.arange(n), H))).max() < 1e-12


def test_davies_harte_agrees_with_cholesky_in_distribution(rng):
    n, H, size = 20, 0.1, 20_000
    a = fgn_davies_harte(n, H, rng, size=size)
    b = fgn_cholesky(n, H, rng, size=size)
    target = toeplitz(fgn_autocov(np.arange(n), H))
    assert np.abs(np.cov(a.T) - target).max() < 0.05
    assert np.abs(np.cov(b.T) - target).max() < 0.05


def test_fbm_self_similarity(rng):
    """Var(W^H_t) = t^{2H} on any grid."""
    H, n, dt = 0.2, 64, 0.25
    paths = np.array([fbm(n, H, dt, rng) for _ in range(4000)])
    t = np.arange(n + 1) * dt
    assert paths[:, 0] == pytest.approx(0.0)
    v = paths.var(axis=0)
    for k in (4, 16, 64):
        assert v[k] == pytest.approx(t[k] ** (2 * H), rel=0.07)
