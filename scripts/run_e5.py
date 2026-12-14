"""E5: tuned vs untuned EuRoC outages, the re-acquisition rule, fault injection, and the no-outage checks.

    python -I scripts/run_e5.py [--parts outages accuracy faults consistency] [--write-results docs/results.md]
                                [--data-root ~/Documents/Code/datasets/euroc] [--binary build-release/run_dataset]

Configs: configs/e5.yaml (rule and faults), configs/euroc.yaml (untuned, E4) and configs/euroc_tuned.yaml (tuned,
scripts/tune_euroc_noise.py), configs/e2_consistency.yaml (simulator). Parts:

* ``outages``: every E4 outage window under every fix-noise seed (``outages.fix_seeds``), untuned and tuned, rule off
  and on; end error, envelope exits, lock-out, error ``recovery_s`` after the outage. Checks that untuned, rule off,
  seed 0 reproduces E4 (``results/euroc/results.json`` when present). Figures docs/figures/e5_outage_tuned.png and
  e5_reacq.png. The longest part: 4 × 450 C++ runs, ~15 min on a fanless M4.
* ``accuracy``: the E4 no-outage runs (seed 0), untuned and tuned, rule off and on; the rule's runs must be
  bit-identical to the runs without it. ATE here is the unaligned RMSE computed directly (no evo needed).
* ``faults``: 20 m jumps and dropout bursts on the synthesized EuRoC fixes (5 sequences × ``faults.seeds``) and on the
  simulator (``faults.sim_runs`` runs); gate detection and false-rejection rates, rule off and on. ~3 min.
* ``consistency``: the E2 50-run NEES/NIS Monte Carlo (and its 10 batches) with the rule off and on, plus one batch
  without the dropout, which must be bit-identical. Python batched filter. ~3 min.

Raw records go to results/e5/ (git-ignored). ``--reuse-outages`` tabulates the outage records of an earlier full run
and reruns only seed 0, which must reproduce them bit for bit (the figures need its curves).
``--write-results`` replaces the ``<!-- e5:tables:<name>:... -->`` blocks of
the parts that ran. The filter is the C++ one for every EuRoC and simulator fault run (parity: tests/test_cpp_parity.py),
the Python one for the Monte Carlo.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "scripts"))
import run_euroc as R  # noqa: E402
from e5_common import replace_marked  # noqa: E402
from navekf_py import consistency, euroc, faults, parity, sim  # noqa: E402
from navekf_py import euroc_eval as ev  # noqa: E402
from navekf_py.eskf import EskfConfig, boxplus  # noqa: E402

FIG = ROOT / "docs" / "figures"
PARTS = ("outages", "accuracy", "faults", "consistency")
FAULT_STREAM = 3
LABEL = {"euroc.yaml": "untuned", "euroc_tuned.yaml": "tuned"}
C_UN, C_TU, C_ENV = "#2a78d6", "#eb6834", "#6b6a64"
INK, GRID = "#1f1f1e", "#e6e5e0"
SMOKE = {"on": False}  # --smoke: first sequence, one seed, 2 simulator runs, 1 Monte Carlo batch (never written)


def load_e5() -> dict:
    return yaml.safe_load((ROOT / "configs" / "e5.yaml").read_text())


def settings(name: str) -> R.Settings:
    s = R.load_settings(ROOT / "configs" / name)
    if SMOKE["on"]:
        s.fix_seeds = 1
    return s


def wanted(i: int) -> bool:
    return not SMOKE["on"] or i == 0


def check_tuned_is_a_copy() -> None:
    """configs/euroc_tuned.yaml may differ from configs/euroc.yaml only in imu_noise and noise_source."""
    a = yaml.safe_load((ROOT / "configs" / "euroc.yaml").read_text())
    b = yaml.safe_load((ROOT / "configs" / "euroc_tuned.yaml").read_text())
    for d in (a, b):
        d.pop("imu_noise", None)
        d.pop("noise_source", None)
    if a != b:
        raise SystemExit("configs/euroc_tuned.yaml differs from configs/euroc.yaml outside imu_noise")


def style(ax):
    ax.grid(True, color=GRID, lw=0.7)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def setup_for(seq, i, s: R.Settings, fix_seed: int, reacq: int | None, target: float) -> euroc.RunSetup:
    cfg = R.eskf_config(s, seq.noise, reacq_after=reacq, reacq_nis_target=target)
    return euroc.prepare_run(seq, i, s.init, replace(s.fixes, seed=fix_seed), cfg)


def error_at(rows: np.ndarray, gt, t_ns: int) -> float:
    post = ev.posterior(rows)
    t = post[:, ev.C_T].astype(np.int64)
    k = max(int(np.searchsorted(t, t_ns, side="right")) - 1, 0)
    return float(np.linalg.norm(post[k, ev.C_P] - euroc.gt_position_at(gt, t[[k]])[0]))


def error_trace(rows: np.ndarray, gt, t0: int, t1: int) -> tuple[np.ndarray, np.ndarray]:
    post = ev.posterior(rows)
    t = post[:, ev.C_T].astype(np.int64)
    m = (t >= t0) & (t <= t1)
    return (t[m] - t0) / 1e9, np.linalg.norm(post[m][:, ev.C_P] - euroc.gt_position_at(gt, t[m]), axis=1)


# ---------------------------------------------------------------------------------------------------- outages


def outage_part(e5: dict, data_root: Path, binary: Path, work: Path, out: Path, reuse: bool = False) -> dict[str, str]:
    """All outage runs, or with ``reuse`` the records of an earlier run (``out/outages.json``) plus a rerun of seed 0
    (the figures need its curves), which must reproduce the cached seed-0 records bit for bit."""
    cached = json.loads((out / "outages.json").read_text()) if reuse else None
    reacq, target = int(e5["reacq"]["after"]), float(e5["reacq"]["nis_target"])
    records, curves, traces = [], {}, {}
    grid = {}
    for cname in e5["euroc_configs"]:
        s = settings(cname)
        for i, name in enumerate(s.sequences):
            if not wanted(i):
                continue
            seq = euroc.load_sequence(data_root, name)
            w = work / name
            for j in range(1 if reuse else s.fix_seeds):
                fix_seed = s.fixes.seed + j * R.SEED_STEP
                for rule in (None, reacq):
                    setup = setup_for(seq, i, s, fix_seed, rule, target)
                    t0, t1 = int(setup.imu.t_ns[0]), int(setup.imu.t_ns[-1])
                    for d in s.durations:
                        for wi, window in enumerate(euroc.outage_windows(t0, t1, d, s.warmup_s, s.recovery_s)):
                            fx = euroc.drop_fixes(setup.fixes, window)
                            rows = ev.run_filter(setup, fx, w, binary)
                            o = ev.score_outage(rows, seq.gt, d, window, fx)
                            up = rows[rows[:, ev.C_KIND] == 1]
                            after = up[:, ev.C_T] >= window[1]
                            rec_ns = window[1] + int(round(s.recovery_s * 1e9))
                            records.append({
                                "config": LABEL[cname], "rule": rule is not None, "seed": fix_seed, "sequence": name,
                                "duration_s": d, "window": wi, "end_error_m": float(o.err_norm[-1]),
                                "end_env_m": float(o.env_norm[-1]), "left_norm": o.left_norm_s is not None,
                                "left_axis": o.left_axis_s is not None, "locked": o.first_accept_after_s is None,
                                "first_accept_after_s": o.first_accept_after_s,
                                "reacq_after": int(np.sum(after & (up[:, ev.C_ACC] == 2))),
                                "error_after_recovery_m": error_at(rows, seq.gt, rec_ns - 1),
                            })  # fmt: skip
                            if j == 0 and rule is None:
                                g = np.linspace(0.0, d, 241)
                                curves.setdefault((LABEL[cname], d), []).append(
                                    (np.interp(g, o.t_since_fix_s, o.err_norm), np.interp(g, o.t_since_fix_s, o.env_norm),
                                     np.interp(g, o.t_since_fix_s, np.any(np.abs(o.err_axes) > 3 * o.sigma_axes, axis=1)))
                                )  # fmt: skip
                                grid[d] = g
                            if j == 0 and LABEL[cname] == "untuned" and d == 60.0:
                                traces[(name, wi, rule is not None)] = error_trace(rows, seq.gt, window[0], rec_ns)
                print(f"{cname} {name} seed {fix_seed}: done", flush=True)
    if reuse:
        seed0 = sorted({r["seed"] for r in cached})[0]
        old = [r for r in cached if r["seed"] == seed0]
        if json.loads(json.dumps(records)) != old:
            raise SystemExit("seed 0 rerun does not reproduce the cached outage records")
        print(f"cached outage records: seed {seed0} reproduced bit for bit ({len(old)} runs); using all {len(cached)}")
        records = cached
    else:
        (out / "outages.json").write_text(json.dumps(records, indent=0))
    check_e4_baseline(records)
    fig_dir = out if SMOKE["on"] else FIG
    plot_outages(curves, grid, fig_dir / "e5_outage_tuned.png")
    plot_reacq(traces, fig_dir / "e5_reacq.png")
    return {"outages": table_outages(records), "outages_seq": table_outages_seq(records)}


def check_e4_baseline(records: list[dict]) -> None:
    """Untuned, rule off, seed 0 must reproduce the E4 end errors (results/euroc/results.json of the last E4 run)."""
    path = ROOT / "results" / "euroc" / "results.json"
    mine = sorted(r["end_error_m"] for r in records if r["config"] == "untuned" and not r["rule"] and r["seed"] == 0)
    if SMOKE["on"]:
        return
    if not path.exists():
        print("note: results/euroc/results.json not found; E4 reproduction not checked")
        return
    e4 = sorted(o["end_error_m"] for r in json.loads(path.read_text())["results"] for o in r["outages"])
    if len(mine) != len(e4):
        raise SystemExit("untuned, rule off, seed 0 does not have E4's outage windows")
    d = np.abs(np.array(mine) - np.array(e4))
    rel = float(np.max(d / np.maximum(np.abs(e4), 1.0)))
    # Under E4's environment (numpy 2.5.4) this matches exactly; another numpy build gives ulp-level input
    # differences that grow over an outage (E4 parity: 1e-10 at 30 s), so allow a relative 1e-9.
    if rel > 1e-9:
        raise SystemExit(f"untuned, rule off, seed 0 does not reproduce E4's outage end errors (max rel. diff {rel:.1e})")
    print(f"E4 reproduced: {int(np.sum(d == 0))}/{len(mine)} end errors identical, max |diff| {d.max():.1e} m")


def per_seed(records: list[dict], key, stat) -> list[float]:
    seeds = sorted({r["seed"] for r in records})
    return [stat([key(r) for r in records if r["seed"] == sd]) for sd in seeds]


def spread(vals: list[float], fmt: str) -> str:
    v = np.asarray(vals, dtype=float)
    return f"{v[0]:{fmt}} / {np.median(v):{fmt}} / {v.min():{fmt}}–{v.max():{fmt}}"


def table_outages(records: list[dict]) -> str:
    lines = [
        "| noise | outage [s] | windows | end error, median over windows [m] | 3σ radius at end, median [m] | "
        "left per-axis 3σ | left ‖e‖ envelope | locked out, rule off | locked out, rule on | "
        "error 5 s after the outage, median, rule off → on [m] |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for cfg in ("untuned", "tuned"):
        for d in sorted({r["duration_s"] for r in records}):
            off = [r for r in records if r["config"] == cfg and r["duration_s"] == d and not r["rule"]]
            on = [r for r in records if r["config"] == cfg and r["duration_s"] == d and r["rule"]]
            n = len([r for r in off if r["seed"] == off[0]["seed"]])
            for a, b in zip(off, on, strict=True):  # the rule acts only after the outage
                assert (a["sequence"], a["seed"], a["window"]) == (b["sequence"], b["seed"], b["window"])
                assert a["end_error_m"] == b["end_error_m"] and a["left_axis"] == b["left_axis"]
            lines.append(
                f"| {cfg} | {d:.0f} | {n} | {spread(per_seed(off, lambda r: r['end_error_m'], np.median), '.1f')} | "
                f"{spread(per_seed(off, lambda r: r['end_env_m'], np.median), '.1f')} | "
                f"{spread(per_seed(off, lambda r: r['left_axis'], sum), '.0f')} | "
                f"{spread(per_seed(off, lambda r: r['left_norm'], sum), '.0f')} | "
                f"{spread(per_seed(off, lambda r: r['locked'], sum), '.0f')} | "
                f"{spread(per_seed(on, lambda r: r['locked'], sum), '.0f')} | "
                f"{np.median([r['error_after_recovery_m'] for r in off]):.2f} → "
                f"{np.median([r['error_after_recovery_m'] for r in on]):.2f} |"
            )
    return "\n".join(lines)


def table_outages_seq(records: list[dict]) -> str:
    lines = [
        "| sequence | outage [s] | windows | end error [m], untuned → tuned | left per-axis 3σ, untuned → tuned | "
        "left ‖e‖, untuned → tuned | locked out, rule off: untuned → tuned |",
        "|---|---|---|---|---|---|---|",
    ]
    seqs = sorted({r["sequence"] for r in records})
    for name in seqs:
        for d in sorted({r["duration_s"] for r in records}):
            cell = {
                cfg: [r for r in records if (r["config"], r["sequence"], r["duration_s"], r["rule"]) == (cfg, name, d, False)]
                for cfg in ("untuned", "tuned")
            }
            n = len([r for r in cell["untuned"] if r["seed"] == 0])
            if n == 0:
                continue

            def med(cfg, key, stat, cell=cell):
                return float(np.median(per_seed(cell[cfg], key, stat)))

            lines.append(
                f"| {name} | {d:.0f} | {n} | {med('untuned', lambda r: r['end_error_m'], np.median):.1f} → "
                f"{med('tuned', lambda r: r['end_error_m'], np.median):.1f} | "
                f"{med('untuned', lambda r: r['left_axis'], sum):.1f} → {med('tuned', lambda r: r['left_axis'], sum):.1f} | "
                f"{med('untuned', lambda r: r['left_norm'], sum):.1f} → {med('tuned', lambda r: r['left_norm'], sum):.1f} | "
                f"{med('untuned', lambda r: r['locked'], sum):.1f} → {med('tuned', lambda r: r['locked'], sum):.1f} |"
            )
    return "\n".join(lines)


def plot_outages(curves: dict, grid: dict, path: Path) -> None:
    durations = sorted(grid)
    fig, axes = plt.subplots(2, len(durations), figsize=(11.5, 6.2), dpi=140, sharex="col",
                             gridspec_kw={"height_ratios": [2.2, 1]})  # fmt: skip
    for c, d in enumerate(durations):
        g = grid[d]
        for cfg, color in (("untuned", C_UN), ("tuned", C_TU)):
            arr = curves[(cfg, d)]
            err = np.array([a[0] for a in arr])
            env = np.array([a[1] for a in arr])
            out = np.array([a[2] for a in arr]) > 0.5
            ax = axes[0, c]
            ax.fill_between(g, np.percentile(err, 25, 0), np.percentile(err, 75, 0), color=color, alpha=0.18, lw=0)
            ax.plot(g, np.median(err, 0), color=color, lw=1.6, label=f"{cfg}: ‖e‖ median, IQR shaded")
            ax.plot(g, np.median(env, 0), color=color, lw=1.1, ls=(0, (4, 3)), label=f"{cfg}: 3√tr P_pp median")
            axes[1, c].plot(g, 100 * out.mean(0), color=color, lw=1.4, label=cfg)
        axes[0, c].set_yscale("log")
        axes[0, c].set_title(f"{d:.0f} s outage ({len(curves[('untuned', d)])} windows, seed 0)", fontsize=10, color=INK)
        axes[1, c].set_xlabel("time since last fix [s]")
        axes[1, c].set_ylim(0, 100)
        style(axes[0, c])
        style(axes[1, c])
    axes[0, 0].set_ylabel("position error [m]")
    axes[1, 0].set_ylabel("windows outside\nper-axis 3σ [%]")
    axes[0, 0].legend(frameon=False, fontsize=7.5, loc="lower right")
    fig.suptitle("E5: outage drift and its 3σ envelope, sensor.yaml noise (untuned) vs tuned noise, EuRoC MH_01–05",
                 fontsize=10.5, color=INK, x=0.01, ha="left")  # fmt: skip
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_reacq(traces: dict, path: Path) -> None:
    names = sorted({k[0] for k in traces})
    fig, axes = plt.subplots(1, len(names), figsize=(2.6 * len(names), 3.3), dpi=140, sharey=True, squeeze=False)
    for ax, name in zip(axes[0], names, strict=True):
        for rule, color, label in ((False, C_UN, "rule off"), (True, C_TU, "rule on")):
            t, e = traces[(name, 0, rule)]
            ax.plot(t, e, color=color, lw=1.4 if rule else 2.2, label=label, zorder=3 if rule else 2)
        ax.axvspan(0, 60, color="#efeeea", lw=0, zorder=0)
        ax.set_yscale("log")
        ax.set_title(name.replace("_", " "), fontsize=9.5, color=INK)
        ax.set_xlabel("time since outage start [s]")
        style(ax)
    axes[0, 0].set_ylabel("position error [m]")
    axes[0, 0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("E5 re-acquisition: first 60 s outage of each sequence (shaded) and the 5 s after it, untuned noise, seed 0",
                 fontsize=10, color=INK, x=0.01, ha="left")  # fmt: skip
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# --------------------------------------------------------------------------------------------------- accuracy


def accuracy_part(e5: dict, data_root: Path, binary: Path, work: Path) -> dict[str, str]:
    reacq, target = int(e5["reacq"]["after"]), float(e5["reacq"]["nis_target"])
    lines = [
        "| noise | sequence | ATE, no alignment [m] | fixes | rejected | longest run of rejections | mean NIS | "
        "rule on: log bit-identical | rule on: re-acquisitions |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for cname in e5["euroc_configs"]:
        s = settings(cname)
        for i, name in enumerate(s.sequences):
            if not wanted(i):
                continue
            seq = euroc.load_sequence(data_root, name)
            logs = {}
            for rule in (None, reacq):
                setup = setup_for(seq, i, s, s.fixes.seed, rule, target)
                logs[rule] = ev.run_filter(setup, setup.fixes, work / name, binary)
            off, on = logs[None], logs[reacq]
            post = ev.posterior(off)
            t = post[:, ev.C_T].astype(np.int64)
            ate = float(np.sqrt(np.mean(np.sum((post[:, ev.C_P] - euroc.gt_position_at(seq.gt, t)) ** 2, axis=1))))
            u = off[off[:, ev.C_KIND] == 1]
            rej = u[:, ev.C_ACC] == 0
            runs = np.diff(np.flatnonzero(np.diff(np.concatenate([[0], rej.astype(int), [0]]))))[::2]
            same = np.array_equal(off, on, equal_nan=True)
            n_re = int(np.sum(on[:, ev.C_ACC] == 2))
            lines.append(
                f"| {LABEL[cname]} | {name} | {ate:.3f} | {len(u)} | {int(rej.sum())} | {int(runs.max()) if len(runs) else 0} | "
                f"{np.mean(u[:, ev.C_NIS]):.2f} | {'yes' if same else '**no**'} | {n_re} |"
            )
            if not same:
                print(f"WARNING: {cname} {name}: the rule changed a no-outage run")
    table = "\n".join(lines)
    print(table)
    return {"accuracy": table}


# ----------------------------------------------------------------------------------------------------- faults


def fault_config(e5: dict) -> faults.FaultConfig:
    f = e5["faults"]
    return faults.FaultConfig(jump_m=float(f["jump_m"]), jump_prob=float(f["jump_prob"]),
                              dropout_rate_hz=float(f["dropout_rate_hz"]), dropout_s=tuple(map(float, f["dropout_s"])),
                              warmup_s=float(f["warmup_s"]))  # fmt: skip


def flags_per_fix(rows: np.ndarray, fixes: list) -> np.ndarray:
    up = rows[rows[:, ev.C_KIND] == 1]
    if len(up) != len(fixes) or not np.array_equal(up[:, ev.C_T].astype(np.int64), [int(f.t_ns) for f in fixes]):
        raise SystemExit("update rows do not line up with the delivered fixes")
    return up[:, ev.C_ACC].astype(int)


def summarize_faults(runs: list[dict]) -> dict:
    tot = {k: sum(r[k] for r in runs) for k in ("jumps", "jumps_rejected", "jumps_reacquired", "clean", "clean_rejected",
                                                "clean_reacquired", "dropouts", "dropped")}  # fmt: skip
    tot["runs"] = len(runs)
    tot["ends_locked"] = sum(r["ends_locked"] for r in runs)
    tot["rmse_median"] = float(np.median([r["rmse_m"] for r in runs]))
    tot["rmse_max"] = float(np.max([r["rmse_m"] for r in runs]))
    tot["clean_rejected_after_dropout"] = sum(r["clean_rejected_after_dropout"] for r in runs)
    return tot


def run_record(flags: np.ndarray, fx: faults.Faulted, err: np.ndarray, t_fix: np.ndarray) -> dict:
    row = faults.gate_table_row(flags, fx.is_jump)
    after = np.zeros(len(t_fix), bool)
    for _, b in fx.dropouts:
        after |= (t_fix >= b) & (t_fix < b + 5 * 10**9)
    accepted_t = t_fix[flags > 0]
    row.update({
        "dropouts": len(fx.dropouts), "dropped": fx.n_dropped, "rmse_m": float(np.sqrt(np.mean(err**2))),
        "ends_locked": bool(len(accepted_t) == 0 or t_fix[-1] - accepted_t[-1] > 5 * 10**9),
        "clean_rejected_after_dropout": int(np.sum(after & ~fx.is_jump & (flags == 0))),
    })  # fmt: skip
    return row


def faults_part(e5: dict, data_root: Path, binary: Path, work: Path, out: Path) -> dict[str, str]:
    reacq, target = int(e5["reacq"]["after"]), float(e5["reacq"]["nis_target"])
    fc = fault_config(e5)
    n_seeds = 1 if SMOKE["on"] else int(e5["faults"]["seeds"])
    results: dict[tuple, list[dict]] = {}

    # EuRoC
    for cname in e5["euroc_configs"]:
        s = settings(cname)
        for i, name in enumerate(s.sequences):
            if not wanted(i):
                continue
            seq = euroc.load_sequence(data_root, name)
            for j in range(n_seeds):
                fix_seed = s.fixes.seed + j * R.SEED_STEP
                for rule in (None, reacq):
                    setup = setup_for(seq, i, s, fix_seed, rule, target)
                    rng = np.random.default_rng(np.random.SeedSequence(fix_seed + i, spawn_key=(FAULT_STREAM,)))
                    fx = faults.inject(setup.fixes, fc, rng)
                    rows = ev.run_filter(setup, fx.fixes, work / name, binary)
                    post = ev.posterior(rows)
                    t = post[:, ev.C_T].astype(np.int64)
                    err = np.linalg.norm(post[:, ev.C_P] - euroc.gt_position_at(seq.gt, t), axis=1)
                    t_fix = np.array([int(f.t_ns) for f in fx.fixes], dtype=np.int64)
                    rec = run_record(flags_per_fix(rows, fx.fixes), fx, err, t_fix)
                    results.setdefault(("EuRoC", LABEL[cname], rule is not None), []).append(rec)
            print(f"faults {cname} {name}: done", flush=True)

    # simulator: configs/e2_consistency.yaml without its fixed dropout
    base = sim.load_config(ROOT / "configs" / "e2_consistency.yaml")
    base = replace(base, gps=replace(base.gps, dropouts=[]))
    L = np.linalg.cholesky(consistency.P0_DEFAULT)
    for i in range(2 if SMOKE["on"] else int(e5["faults"]["sim_runs"])):
        sd = base.seed + i
        r = sim.simulate(replace(base, seed=sd))
        z = np.random.default_rng(np.random.SeedSequence(sd, spawn_key=(2,))).standard_normal(15)
        x0 = boxplus(r.truth.state(0), -(L @ z))
        fx = faults.inject(r.gps, fc, np.random.default_rng(np.random.SeedSequence(sd, spawn_key=(FAULT_STREAM,))))
        for rule in (None, reacq):
            cfg = EskfConfig(noise=base.imu_noise, g=base.g, lever_arm=np.asarray(base.gps.lever_arm),
                             reacq_after=rule, reacq_nis_target=target)  # fmt: skip
            case = parity.Case(r.imu_consistent, fx.fixes, x0, consistency.P0_DEFAULT, cfg)
            d = work / "sim"
            parity.write_case(case, d)
            rows = ev.run_cpp(binary, d / "imu.csv", d / "gps.csv", d / "config.yaml", d)
            post = ev.posterior(rows)
            err = np.linalg.norm(post[:, ev.C_P] - r.p_ref_consistent, axis=1)
            t_fix = np.array([int(f.t_ns) for f in fx.fixes], dtype=np.int64)
            results.setdefault(("simulator", "consistent", rule is not None), []).append(
                run_record(flags_per_fix(rows, fx.fixes), fx, err, t_fix)
            )
    print("faults simulator: done", flush=True)

    summary = {f"{k[0]}|{k[1]}|{'on' if k[2] else 'off'}": summarize_faults(v) for k, v in results.items()}
    (out / "faults.json").write_text(json.dumps({"summary": summary, "runs": {f"{k}": v for k, v in results.items()}}, indent=0))
    lines = [
        "| data | noise | rule | runs | dropout bursts | jumps delivered | detection rate | jumps accepted by the rule | "
        "clean fixes | false-rejection rate | of which ≤ 5 s after a dropout | re-acquisitions on clean fixes | "
        "runs ending locked out | position RMSE, median / max [m] |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for key, t in summary.items():
        data, noise, rule = key.split("|")
        lines.append(
            f"| {data} | {noise} | {rule} | {t['runs']} | {t['dropouts']} | {t['jumps']} | "
            f"{100 * t['jumps_rejected'] / t['jumps']:.1f}% | {t['jumps_reacquired']} | {t['clean']} | "
            f"{100 * t['clean_rejected'] / t['clean']:.2f}% | {t['clean_rejected_after_dropout']} | {t['clean_reacquired']} | "
            f"{t['ends_locked']} | {t['rmse_median']:.2f} / {t['rmse_max']:.2f} |"
        )
    table = "\n".join(lines)
    print(table)
    return {"faults": table}


# ------------------------------------------------------------------------------------------------ consistency


def consistency_part(e5: dict) -> dict[str, str]:
    reacq, target = int(e5["reacq"]["after"]), float(e5["reacq"]["nis_target"])
    cfg = sim.load_config(ROOT / "configs" / "e2_consistency.yaml")
    base = consistency.McConfig(sim=cfg, n_runs=50, seed=cfg.seed)
    lines = [
        "| batch (N = 50) | seeds | NEES mean, off → on | NIS mean, off → on | rejected, off → on | "
        "runs where the rule fired | max \\|ΔNEES\\| over the other runs | runs with ≥ 10 s of rejections, off → on |",
        "|---|---|---|---|---|---|---|---|",
    ]

    def locked(r):
        return int(np.sum((~r.accepted).sum(0) > 100))

    for j in range(1 if SMOKE["on"] else 10):
        sd = cfg.seed + 50 * j
        off = consistency.monte_carlo(replace(base, seed=sd))
        on = consistency.monte_carlo(replace(base, seed=sd, reacq_after=reacq, reacq_nis_target=target))
        so, sn = consistency.summarize(off), consistency.summarize(on)
        other = np.setdiff1d(np.arange(50), on.reacq_runs)
        dmax = float(np.max(np.abs(on.nees[:, other] - off.nees[:, other])))
        lines.append(
            f"| {j} | {sd}–{sd + 49} | {so['nees_mean']:.2f} → {sn['nees_mean']:.2f} | "
            f"{so['nis_mean']:.2f} → {sn['nis_mean']:.2f} | "
            f"{100 * so['reject_rate']:.2f}% → {100 * sn['reject_rate']:.2f}% | {len(on.reacq_runs)} "
            f"{list(map(int, on.reacq_runs + sd)) if len(on.reacq_runs) else ''} | {dmax:.1e} | {locked(off)} → {locked(on)} |"
        )
        print(lines[-1], flush=True)
    # no dropout: the rule must not change anything
    nd = replace(cfg, gps=replace(cfg.gps, dropouts=[]))
    off = consistency.monte_carlo(replace(base, sim=nd))
    on = consistency.monte_carlo(replace(base, sim=nd, reacq_after=reacq, reacq_nis_target=target))
    same = all(np.array_equal(getattr(off, k), getattr(on, k)) for k in ("nees", "err", "sigma", "nis", "accepted"))
    so = consistency.summarize(off)
    tail = (
        f"\nWithout the dropout (batch 0, seeds {cfg.seed}–{cfg.seed + 49}): the rule fired in {len(on.reacq_runs)} runs and "
        f"NEES, errors, sigmas, NIS and gate decisions are {'bit-identical' if same else '**not identical**'} with it on and off "
        f"(NEES mean {so['nees_mean']:.2f}, NIS mean {so['nis_mean']:.2f}, {100 * so['reject_rate']:.2f}% rejected)."
    )
    print(tail)
    return {"consistency": "\n".join(lines) + "\n" + tail}


# ------------------------------------------------------------------------------------------------------- main


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parts", nargs="*", default=list(PARTS), choices=PARTS)
    ap.add_argument("--data-root", type=Path, default=R.DEFAULT_DATA)
    ap.add_argument("--binary", type=Path, default=ROOT / "build-release" / "run_dataset")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "e5")
    ap.add_argument("--write-results", type=Path, default=None)
    ap.add_argument(
        "--reuse-outages",
        action="store_true",
        help="tabulate results/e5/outages.json from an earlier run; rerun only seed 0 (checked bit for bit)",
    )
    ap.add_argument("--smoke", action="store_true", help="a quick subset to check the script; cannot write results")
    args = ap.parse_args()
    if args.smoke:
        if args.write_results:
            raise SystemExit("--smoke cannot write results")
        SMOKE["on"] = True
        args.out = args.out.parent / "e5_smoke"
    e5 = load_e5()
    check_tuned_is_a_copy()
    needs_binary = set(args.parts) & {"outages", "accuracy", "faults"}
    if needs_binary and not args.binary.exists():
        raise SystemExit(f"C++ binary not found: {args.binary}")
    args.out.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    tables: dict[str, str] = {}
    work = Path(tempfile.mkdtemp(dir=args.out))
    try:
        if "accuracy" in args.parts:
            tables.update(accuracy_part(e5, args.data_root, args.binary, work))
        if "consistency" in args.parts:
            tables.update(consistency_part(e5))
        if "faults" in args.parts:
            tables.update(faults_part(e5, args.data_root, args.binary, work, args.out))
        if "outages" in args.parts:
            tables.update(outage_part(e5, args.data_root, args.binary, work, args.out, args.reuse_outages))
    finally:
        shutil.rmtree(work, ignore_errors=True)
    for k, t in tables.items():
        print(f"\n[{k}]\n{t}")
    if args.write_results:
        replace_marked(args.write_results, tables)


if __name__ == "__main__":
    main()
