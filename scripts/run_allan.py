"""E5: validate the Allan deviation (python/navekf_py/allan.py) on the simulator, where the noise is known.

    python -I scripts/run_allan.py [--hours 4] [--seed 0] [--write-results docs/results.md]

Draws ``--hours`` of still-IMU errors from ``sim.imu_noise`` with the densities of configs/sim.yaml (white noise plus
bias random walk, conventions §4), computes the overlapping Allan deviation per axis, and recovers the white-noise
density from the τ^−½ slope and the random walk from the τ^+½ slope. Writes docs/figures/e5_allan_sim.png and prints
the table (``--write-results`` replaces it between the ``<!-- e5:tables:allan:... -->`` markers). About 15 s.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "scripts"))
from e5_common import replace_marked  # noqa: E402
from navekf_py import allan, sim  # noqa: E402

FS = 200.0
COLORS = ["#2a78d6", "#eb6834", "#1baf7a"]
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e6e5e0"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hours", type=float, default=4.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--write-results", type=Path, default=None)
    args = ap.parse_args()

    noise = sim.load_config(ROOT / "configs" / "sim.yaml").imu_noise
    n = int(args.hours * 3600 * FS)
    acc, gyr, _, _ = sim.imu_noise(n, 1.0 / FS, noise, np.random.default_rng(args.seed))
    tau, ad, _ = allan.overlapping_adev(np.hstack([acc, gyr]), FS)

    sensors = [
        ("accelerometer", "m/s²/√Hz", "m/s³/√Hz", noise.sigma_a, noise.sigma_ba, slice(0, 3)),
        ("gyroscope", "rad/s/√Hz", "rad/s²/√Hz", noise.sigma_g, noise.sigma_bg, slice(3, 6)),
    ]
    lines = [
        f"{args.hours:g} h of simulated still IMU at {FS:.0f} Hz, seed {args.seed}, densities of `configs/sim.yaml`. "
        "N is read at τ = 1 s on the fitted τ^−½ line, K at τ = 3 s on the fitted τ^+½ line.",
        "",
        "| sensor | axis | N true | N recovered | error | τ range used [s] | K true | K recovered | error | τ range used [s] |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    fits = {}
    for name, _, _, N, K, cols in sensors:
        for j, c in enumerate(range(cols.start, cols.stop)):
            w = allan.fit_slope(tau, ad[:, c], allan.WHITE)
            r = allan.fit_slope(tau, ad[:, c], allan.RANDOM_WALK)
            fits[c] = (w, r)
            lines.append(
                f"| {name} | {'xyz'[j]} | {N:.3g} | {w.coefficient:.3g} | {100 * (w.coefficient / N - 1):+.1f}% | "
                f"{w.tau_lo:.3g}–{w.tau_hi:.3g} | {K:.3g} | {r.coefficient:.3g} | {100 * (r.coefficient / K - 1):+.1f}% | "
                f"{r.tau_lo:.3g}–{r.tau_hi:.3g} |"
            )
    table = "\n".join(lines)
    print(table)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=150)
    for ax, (name, u_n, u_k, N, K, cols) in zip(axes, sensors, strict=True):
        for j, c in enumerate(range(cols.start, cols.stop)):
            ax.loglog(tau, ad[:, c], color=COLORS[j], lw=1.3, label=f"{'xyz'[j]} axis")
        ax.loglog(tau, allan.model_adev(tau, N, K), color=INK, lw=1.0, ls=(0, (4, 3)), label="true model √(N²/τ + K²τ/3)")
        w, r = fits[cols.start]
        ax.loglog(tau, w.coefficient / np.sqrt(tau), color=MUTED, lw=0.8, ls=":", label="fitted τ^−½, τ^+½ (x axis)")
        ax.loglog(tau, r.coefficient * np.sqrt(tau / 3.0), color=MUTED, lw=0.8, ls=":")
        ax.plot([1.0], [w.coefficient], "o", color=INK, ms=4)
        ax.plot([3.0], [r.coefficient], "s", color=INK, ms=4)
        ax.set_ylim(min(ad[:, cols].min(), r.coefficient) / 2, ad[:, cols].max() * 3)
        ax.set_title(f"{name}: N = {N:.3g} {u_n}, K = {K:.3g} {u_k}", fontsize=9.5, color=INK, loc="left")
        ax.set_xlabel("τ [s]", color=INK)
        ax.grid(True, which="both", color=GRID, lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("overlapping Allan deviation", color=INK)
    axes[0].legend(frameon=False, fontsize=7.5, loc="lower left")
    fig.suptitle(f"E5 Allan deviation on the simulator ({args.hours:g} h, seed {args.seed}): ● N at τ = 1 s, ■ K at τ = 3 s",
                 fontsize=10.5, color=INK, x=0.01, ha="left")  # fmt: skip
    fig.tight_layout()
    out = ROOT / "docs" / "figures" / "e5_allan_sim.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"\nwrote {out.relative_to(ROOT)}")
    if args.write_results:
        replace_marked(args.write_results, {"allan": table})


if __name__ == "__main__":
    main()
