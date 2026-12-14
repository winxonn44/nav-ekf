"""E5: overlapping Allan deviation and the τ^∓½ slope fits."""

import numpy as np
import pytest

from navekf_py import allan, sim
from navekf_py.types import ImuNoise

FS = 200.0


def naive_adev(x: np.ndarray, fs: float, m: int) -> float:
    """The overlapping estimator written out from cluster averages, as a check on the cumsum version."""
    avg = np.array([x[k : k + m].mean() for k in range(len(x) - m + 1)])
    d = avg[m:] - avg[:-m]
    return float(np.sqrt(0.5 * np.mean(d * d)))


def test_matches_the_cluster_average_definition():
    x = np.random.default_rng(1).standard_normal(2000)
    m = np.array([1, 3, 10, 50, 300])
    _, ad, n = allan.overlapping_adev(x, FS, m)
    for mi, a in zip(m, ad, strict=True):
        assert a == pytest.approx(naive_adev(x, FS, int(mi)), rel=1e-10)
    np.testing.assert_array_equal(n, 2001 - 2 * m)


def test_axes_are_independent_columns():
    x = np.random.default_rng(2).standard_normal((5000, 3))
    tau, ad, _ = allan.overlapping_adev(x, FS)
    for i in range(3):
        _, ad_i, _ = allan.overlapping_adev(x[:, i], FS)
        np.testing.assert_allclose(ad[:, i], ad_i, rtol=1e-12)
    assert np.all(np.diff(tau) > 0)


def test_rejects_cluster_sizes_out_of_range():
    with pytest.raises(ValueError):
        allan.overlapping_adev(np.zeros(100), FS, np.array([50]))
    with pytest.raises(ValueError):
        allan.overlapping_adev(np.zeros(100), FS, np.array([0]))


def test_white_noise_density_from_the_minus_half_slope():
    N = 2e-3
    acc, _, _, _ = sim.imu_noise(int(600 * FS), 1 / FS, ImuNoise(sigma_a=N), np.random.default_rng(3))
    tau, ad, _ = allan.overlapping_adev(acc, FS)
    for i in range(3):
        fit = allan.fit_slope(tau, ad[:, i], allan.WHITE)
        assert fit.coefficient == pytest.approx(N, rel=0.03)
        assert fit.n_points >= 10
    assert np.median(allan.local_slopes(tau, ad[:, 0])) == pytest.approx(-0.5, abs=0.05)


def test_random_walk_from_the_plus_half_slope():
    K = 3e-3
    acc, _, _, _ = sim.imu_noise(int(1800 * FS), 1 / FS, ImuNoise(sigma_ba=K), np.random.default_rng(4))
    tau, ad, _ = allan.overlapping_adev(acc, FS)
    for i in range(3):
        fit = allan.fit_slope(tau, ad[:, i], allan.RANDOM_WALK)
        assert fit.coefficient == pytest.approx(K, rel=0.15)


def test_both_terms_and_the_model_curve():
    n = ImuNoise(sigma_a=2e-3, sigma_ba=3e-3)
    acc, _, _, _ = sim.imu_noise(int(1800 * FS), 1 / FS, n, np.random.default_rng(5))
    tau, ad, _ = allan.overlapping_adev(acc[:, 0], FS)
    assert allan.fit_slope(tau, ad, allan.WHITE).coefficient == pytest.approx(n.sigma_a, rel=0.05)
    assert allan.fit_slope(tau, ad, allan.RANDOM_WALK).coefficient == pytest.approx(n.sigma_ba, rel=0.2)
    model = allan.model_adev(tau, n.sigma_a, n.sigma_ba)
    short = tau < 30
    np.testing.assert_allclose(ad[short], model[short], rtol=0.15)


def test_fit_raises_without_the_slope():
    tau = np.logspace(-2, 1, 20)
    with pytest.raises(ValueError):
        allan.fit_slope(tau, 1e-3 * tau**0.0, allan.WHITE)
