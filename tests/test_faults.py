"""E5 fault injection: seeded, at the configured rates, with labels that line up with the delivered fixes."""

import numpy as np
import pytest

from navekf_py import faults
from navekf_py.types import PositionFix

NS = 1_000_000_000


def clean_fixes(duration_s=600.0, rate_hz=10.0):
    t = np.arange(0, int(duration_s * rate_hz) + 1) * int(NS / rate_hz)
    return [PositionFix(np.int64(ti), np.array([float(k), 0.0, 0.0]), 0.1) for k, ti in enumerate(t)]


def test_same_seed_same_faults_and_labels_line_up():
    fx = clean_fixes()
    a = faults.inject(fx, faults.FaultConfig(), np.random.default_rng(1))
    b = faults.inject(fx, faults.FaultConfig(), np.random.default_rng(1))
    assert a.dropouts == b.dropouts
    np.testing.assert_array_equal(a.is_jump, b.is_jump)
    assert len(a.fixes) == len(a.is_jump) == a.n_scheduled - a.n_dropped
    orig = {int(f.t_ns): f.p_W for f in fx}
    for f, j in zip(a.fixes, a.is_jump, strict=True):
        d = np.linalg.norm(f.p_W - orig[int(f.t_ns)])
        assert d == pytest.approx(20.0) if j else d == 0.0


def test_rates_and_windows():
    cfg = faults.FaultConfig(jump_prob=0.05, dropout_rate_hz=0.05, dropout_s=(1.0, 3.0), warmup_s=20.0)
    fx = clean_fixes(3000.0)
    out = faults.inject(fx, cfg, np.random.default_rng(2))
    t = np.array([int(f.t_ns) for f in out.fixes])
    assert out.is_jump.mean() == pytest.approx(0.05, abs=0.01)
    assert not np.any(out.is_jump & (t < 20 * NS))
    lengths = np.array([b - a for a, b in out.dropouts]) / NS
    assert lengths.min() >= 1.0 and lengths.max() <= 3.0
    # bursts are a Poisson process over the time not already in a burst: ~0.05 per second
    rate = len(out.dropouts) / ((3000.0 - 25.0) - lengths.sum())
    assert rate == pytest.approx(0.05, rel=0.2)
    for a, b in out.dropouts:
        assert not np.any((t >= a) & (t < b))
        assert a >= 20 * NS and b <= int(fx[-1].t_ns) - 5 * NS


def test_gate_table_counts():
    flags = np.array([0, 1, 2, 0, 1, 1])
    is_jump = np.array([True, True, True, False, False, False])
    row = faults.gate_table_row(flags, is_jump)
    assert row == {"jumps": 3, "jumps_rejected": 1, "jumps_reacquired": 1, "clean": 3, "clean_rejected": 1, "clean_reacquired": 0}
    with pytest.raises(ValueError):
        faults.gate_table_row(flags[:3], is_jump)
