"""Overlapping Allan deviation and the two slope fits used for IMU noise identification (E5).

For a rate signal ``x`` sampled at ``fs`` (gyro [rad/s] or accelerometer [m/s²]) with integral
``θ_k = Σ_{i<k} x_i / fs``, the overlapping Allan variance at ``τ = m / fs`` is (IEEE Std 952, annex C)

    σ²(τ) = 1 / (2 τ² (K − 2m)) · Σ_{k=0}^{K−2m−1} (θ_{k+2m} − 2 θ_{k+m} + θ_k)²,

with ``K + 1`` integral samples. For the noise model of conventions §4:

* white noise of density ``N`` (``σ_a``, ``σ_g``) gives ``σ(τ) = N / √τ``: a ``τ^−½`` slope, read at ``τ = 1 s``;
* a bias random walk of density ``K`` (``σ_ba``, ``σ_bg``) gives ``σ(τ) = K √(τ/3)``: a ``τ^+½`` slope, read at ``τ = 3 s``.

``fit_slope`` fits a line of fixed slope to the points whose local log-log slope is within ``tol`` of it, and
returns the coefficient. Nothing here knows about a particular sensor; ``scripts/run_allan.py`` checks it against
the simulator, where ``N`` and ``K`` are known.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

WHITE, RANDOM_WALK = -0.5, 0.5


def cluster_sizes(n_samples: int, per_decade: int = 10, max_fraction: float = 0.1) -> np.ndarray:
    """Log-spaced cluster sizes ``m`` from 1 to ``max_fraction · n_samples``, unique integers."""
    m_max = max(1, int(max_fraction * n_samples))
    m = np.unique(np.round(np.logspace(0, np.log10(m_max), int(np.log10(m_max) * per_decade) + 1)).astype(np.int64))
    return m[m >= 1]


def overlapping_adev(x: np.ndarray, fs: float, m: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Overlapping Allan deviation of a rate signal ``x`` (``(K,)`` or ``(K, A)`` for ``A`` axes).

    Returns ``(tau [s], adev (len(m),) or (len(m), A), n_terms)``; ``n_terms = K + 1 − 2m`` is the number of overlapping
    differences behind each value (``K + 1`` integral samples).
    """
    x = np.asarray(x, dtype=float)
    squeeze = x.ndim == 1
    if squeeze:
        x = x[:, None]
    K = len(x)
    if m is None:
        m = cluster_sizes(K)
    m = np.asarray(m, dtype=np.int64)
    if np.any(m < 1) or np.any(2 * m >= K):
        raise ValueError("cluster sizes must satisfy 1 <= m < K/2")
    theta = np.vstack([np.zeros((1, x.shape[1])), np.cumsum(x, axis=0)]) / fs
    out = np.empty((len(m), x.shape[1]))
    for i, mi in enumerate(m):
        d = theta[2 * mi :] - 2.0 * theta[mi:-mi] + theta[: -2 * mi]
        tau = mi / fs
        out[i] = np.sqrt(np.sum(d * d, axis=0) / (2.0 * tau * tau * (K + 1 - 2 * mi)))
    tau = m / fs
    return tau, (out[:, 0] if squeeze else out), K + 1 - 2 * m


def local_slopes(tau: np.ndarray, adev: np.ndarray) -> np.ndarray:
    """``d log σ / d log τ`` at every point (``np.gradient`` on the log-log curve)."""
    return np.gradient(np.log(adev), np.log(tau), axis=0)


@dataclass
class SlopeFit:
    coefficient: float  # N (at τ = 1 s) for the white slope, K (at τ = 3 s) for the random walk
    tau_lo: float  # range of τ used [s]
    tau_hi: float
    n_points: int


def fit_slope(tau: np.ndarray, adev: np.ndarray, slope: float, tol: float = 0.1) -> SlopeFit:
    """Fit ``log σ = slope · log τ + c`` with the slope fixed, over the points with local slope within ``tol``.

    The longest contiguous run of such points is used (the curve crosses a slope only once per regime). The
    coefficient is ``σ(1 s)`` for ``slope = −½`` (white noise density ``N``) and ``σ(3 s)/1`` for ``slope = +½``
    (random walk ``K``, since ``σ = K √(τ/3)``). Raises if no point qualifies.
    """
    tau, adev = np.asarray(tau, dtype=float), np.asarray(adev, dtype=float)
    ok = np.abs(local_slopes(tau, adev) - slope) <= tol
    if not np.any(ok):
        raise ValueError(f"no part of the curve has slope {slope:+.1f} ± {tol}")
    # longest contiguous run of qualifying points
    best, start = (0, 0), None
    for i, flag in enumerate(np.append(ok, False)):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            if i - start > best[1] - best[0]:
                best = (start, i)
            start = None
    sel = slice(*best)
    c = float(np.mean(np.log(adev[sel]) - slope * np.log(tau[sel])))  # log σ(1 s) on the fitted line
    tau_read = 1.0 if slope == WHITE else 3.0
    coef = float(np.exp(c + slope * np.log(tau_read)))
    return SlopeFit(coef, float(tau[sel][0]), float(tau[sel][-1]), best[1] - best[0])


def model_adev(tau: np.ndarray, N: float, K: float) -> np.ndarray:
    """``σ(τ) = √(N²/τ + K² τ / 3)``: white noise plus random walk."""
    tau = np.asarray(tau, dtype=float)
    return np.sqrt(N * N / tau + K * K * tau / 3.0)
