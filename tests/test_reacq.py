"""E5: the post-outage re-acquisition rule (python/navekf_py/eskf.py docstring)."""

import logging

import numpy as np
import pytest

from navekf_py import eskf, parity
from navekf_py.consistency import P0_DEFAULT
from navekf_py.eskf import ESKF, EskfConfig
from navekf_py.types import PositionFix

NOISE = parity.NOISE


def lockout_case(reacq_after):
    case = parity.lockout()
    case.cfg = EskfConfig(noise=NOISE, lever_arm=parity.LEVER, reacq_after=reacq_after)
    return case


def run_case(case):
    f = ESKF(case.x0, case.P0, case.cfg, t0_ns=int(case.imu.t_ns[0]))
    ups = eskf.run(f, case.imu, case.fixes)
    return f, ups


def test_off_by_default_and_the_lockout_stays():
    assert EskfConfig(noise=NOISE).reacq_after is None
    f, ups = run_case(lockout_case(None))
    late = [u for u in ups if u.t_ns >= 5 * 10**9]
    assert len(late) == 51 and not any(bool(u.accepted) for u in late)
    assert f.reacquisitions == []


def test_fires_on_the_nth_consecutive_rejection_and_logs_it(caplog):
    with caplog.at_level(logging.WARNING, logger="navekf_py.eskf"):
        f, ups = run_case(lockout_case(5))
    late = [u for u in ups if u.t_ns >= 5 * 10**9]
    assert [bool(u.accepted) for u in late[:5]] == [False] * 4 + [True]
    first = f.reacquisitions[0]
    assert first.t_ns == int(late[4].t_ns) and first.rejected_before == 4
    assert first.nis == pytest.approx(float(late[4].nis)) and first.nis > eskf.GATE_99_3DOF
    assert first.alpha > eskf.GATE_99_3DOF / 3.0
    assert bool(late[4].reacquired)
    # NIS against the scaled covariance (S is reported after scaling) is at most the target
    y, S = late[4].y, late[4].S
    assert float(y @ np.linalg.solve(S, y)) <= 3.0
    assert len(caplog.records) == len(f.reacquisitions) >= 1
    assert "re-acquired" in caplog.records[0].getMessage()
    # the log marks the row with 2
    L = f.log.arrays()
    up = L["kind"] == 1
    assert np.sum(L["accepted"][up] == 2) == len(f.reacquisitions)
    # the filter follows the (shifted) fixes again by the end
    assert bool(late[-1].accepted)


def test_count_resets_on_acceptance():
    x0 = parity.golden().x0
    f = ESKF(x0, P0_DEFAULT, EskfConfig(noise=NOISE, reacq_after=3))
    far = PositionFix(np.int64(0), x0.p + 50.0, 1.0)
    assert not f.update_position(far).accepted and not f.update_position(far).accepted
    assert int(f.consecutive_rejections) == 2
    assert f.update_position(PositionFix(np.int64(0), f.x.p.copy(), 1.0)).accepted
    assert int(f.consecutive_rejections) == 0
    assert not f.update_position(far).accepted
    assert f.reacquisitions == []


def test_isolated_rejections_leave_the_run_bit_identical():
    case = parity.noisy()  # 7 rejections, never two in a row
    off = run_case(case)[0].log.arrays()
    case.cfg = EskfConfig(noise=NOISE, lever_arm=parity.LEVER, reacq_after=2)
    f_on = run_case(case)[0]
    on = f_on.log.arrays()
    assert f_on.reacquisitions == []
    for k in ("t_ns", "kind", "x", "P_diag", "nis", "accepted"):
        np.testing.assert_array_equal(on[k], off[k])


def test_batched_runs_reacquire_independently():
    """Two runs in one batch: only the one whose fixes jump re-acquires; the other matches its single run."""
    case = parity.lockout()
    clean = parity._noisy_run(10.0, seed=6, dropouts=[[3.0, 5.0]]).gps
    assert [int(f.t_ns) for f in clean] == [int(f.t_ns) for f in case.fixes]
    fixes = [PositionFix(a.t_ns, np.stack([a.p_W, b.p_W]), a.sigma) for a, b in zip(case.fixes, clean, strict=True)]
    cfg = EskfConfig(noise=NOISE, lever_arm=parity.LEVER, reacq_after=5)
    x0 = case.x0
    xb = type(x0)(*(np.stack([getattr(x0, k)] * 2) for k in ("p", "v", "q", "ba", "bg")))
    fb = ESKF(xb, case.P0, cfg, t0_ns=int(case.imu.t_ns[0]))
    eskf.run(fb, case.imu, fixes)
    assert {r.run for r in fb.reacquisitions} == {0}

    single_cfg = EskfConfig(noise=NOISE, lever_arm=parity.LEVER, reacq_after=5)
    for run, fx in ((0, case.fixes), (1, clean)):
        fs = ESKF(case.x0, case.P0, single_cfg, t0_ns=int(case.imu.t_ns[0]))
        eskf.run(fs, case.imu, fx)
        np.testing.assert_allclose(fb.x.p[run], fs.x.p, atol=1e-9)
        np.testing.assert_allclose(fb.P[run], fs.P, atol=1e-9, rtol=1e-9)


@pytest.mark.parametrize("kw", [dict(reacq_after=0), dict(reacq_after=3, gate=None), dict(reacq_after=3, reacq_nis_target=20.0)])
def test_bad_settings_are_errors(kw):
    with pytest.raises(ValueError):
        EskfConfig(noise=NOISE, **kw)
