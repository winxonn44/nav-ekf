"""E5: derive the tuned EuRoC IMU noise (configs/euroc_tuned.yaml) from the ADIS16448 datasheet and ground-truth residuals.

    python -I scripts/tune_euroc_noise.py [--data-root ~/Documents/Code/datasets/euroc] [--write-results docs/results.md]

For every sequence, over the span the filter runs on (end of the still segment to the end of ground truth):

* gyro residual  ``r_g = ω_m − b_g,GT − Log(q_k* ⊗ q_{k+1}) / dt``;
* accel residual ``r_a = a_m − b_a,GT − R_kᵀ ((v_{k+1} − v_k)/dt + g e_z)``,

with ground truth matched to the nearest IMU sample. The residual is what the filter has to treat as noise when it is
scored against this ground truth: vibration, unmodelled motion and ground-truth error together, so it is **not** an
Allan characterization of the sensor. Its overlapping Allan deviation at τ = 1 s is the effective white density
(``σ(τ)√τ`` changes by less than 2× between 0.1 and 10 s, so the residual is close to white there; the table shows
it). Bias random walk is read from the ground-truth bias tracks
(RMS of 10 s increments / √10).

Rule, fixed before any tuned filter run:
* white density = max(datasheet noise density, median over sequences of the axis-RMS residual Allan deviation at 1 s),
  rounded to 2 significant digits;
* bias random walk = sensor.yaml, kept: the ground-truth tracks imply less and the datasheet gives no random walk.

Checks that configs/euroc_tuned.yaml holds exactly these values and prints the table (``--write-results`` replaces it
between the ``<!-- e5:tables:tuning:... -->`` markers). Under a minute; no filter run.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "scripts"))
from e5_common import replace_marked  # noqa: E402
from navekf_py import allan, euroc, so3  # noqa: E402

DEFAULT_DATA = Path.home() / "Documents/Code/datasets/euroc"
DEG = np.pi / 180.0
G0 = 9.80665
# ADIS16448 datasheet, typical values (Analog Devices, Rev. H). Only the two noise densities enter the rule.
DATASHEET = {
    "gyro_noise_density": 0.0135 * DEG,  # 0.0135 °/s/√Hz → rad/s/√Hz
    "gyro_arw": 0.66 * DEG / 60.0,  # 0.66 °/√h → rad/s/√Hz
    "gyro_bias_stability": 14.5 * DEG / 3600.0,  # 14.5 °/h → rad/s
    "accel_noise_density": 0.23e-3 * G0,  # 0.23 mg/√Hz → m/s²/√Hz
    "accel_bias_stability": 0.25e-3 * G0,  # 0.25 mg → m/s²
}
TAUS = (0.1, 1.0, 10.0)
RW_WINDOW_S = 10.0


def round2(x: float) -> float:
    return float(f"{x:.2g}")


def residuals(seq: euroc.Sequence, t_start_ns: int, g: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    gt, imu = seq.gt, seq.imu
    keep = gt.t_ns >= t_start_ns
    t, q, v, bg, ba = gt.t_ns[keep], gt.q[keep], gt.v[keep], gt.bg[keep], gt.ba[keep]
    i = np.clip(np.searchsorted(imu.t_ns, t), 1, len(imu.t_ns) - 1)
    i = np.where(np.abs(imu.t_ns[i - 1] - t) < np.abs(imu.t_ns[i] - t), i - 1, i)  # nearest IMU sample
    dt = np.diff(t).astype(float) * 1e-9
    w_gt = so3.log(so3.quat_mul(so3.quat_conj(q[:-1]), q[1:])) / dt[:, None]
    f_W = (v[1:] - v[:-1]) / dt[:, None] + np.array([0.0, 0.0, g])
    f_B = np.einsum("kji,kj->ki", so3.quat_to_rot(q[:-1]), f_W)
    r_g = imu.gyr[i[:-1]] - bg[:-1] - w_gt
    r_a = imu.acc[i[:-1]] - ba[:-1] - f_B
    return r_a, r_g, ba, bg


def bias_rw(b: np.ndarray, fs: float) -> float:
    n = int(round(RW_WINDOW_S * fs))
    inc = b[n:] - b[:-n]
    return float(np.sqrt(np.mean(inc**2)) / np.sqrt(RW_WINDOW_S))  # axis-RMS


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--write-results", type=Path, default=None)
    args = ap.parse_args()
    base = yaml.safe_load((ROOT / "configs" / "euroc.yaml").read_text())
    tuned_cfg = yaml.safe_load((ROOT / "configs" / "euroc_tuned.yaml").read_text())
    init = euroc.InitConfig(**{k: float(v) for k, v in base["init"].items()})
    g = float(base["g"])

    rows, per_seq = [], {"a": [], "g": [], "ba": [], "bg": []}
    yaml_noise = None
    for name in base["sequences"]:
        seq = euroc.load_sequence(args.data_root, name)
        yaml_noise = seq.noise
        still = euroc.select_still_segment(seq, init)
        r_a, r_g, ba, bg = residuals(seq, still.t_end_ns, g)
        fs = seq.rate_hz
        m = np.array([int(round(t * fs)) for t in TAUS])
        tau, ad_a, _ = allan.overlapping_adev(r_a, fs, m)
        _, ad_g, _ = allan.overlapping_adev(r_g, fs, m)
        eff_a = np.sqrt(np.mean(ad_a**2, axis=1)) * np.sqrt(tau)  # axis-RMS σ(τ)√τ
        eff_g = np.sqrt(np.mean(ad_g**2, axis=1)) * np.sqrt(tau)
        j1 = TAUS.index(1.0)
        per_seq["a"].append(eff_a[j1])
        per_seq["g"].append(eff_g[j1])
        per_seq["ba"].append(bias_rw(ba, fs))
        per_seq["bg"].append(bias_rw(bg, fs))
        axes_a = ad_a[j1] * 1.0
        axes_g = ad_g[j1] * 1.0
        rows.append(
            f"| {name} | {len(r_a) / fs:.0f} | "
            + " / ".join(f"{v:.3f}" for v in eff_a)
            + f" | {' / '.join(f'{v:.3f}' for v in axes_a)} | "
            + " / ".join(f"{v:.2e}" for v in eff_g)
            + f" | {' / '.join(f'{v:.1e}' for v in axes_g)} | {per_seq['ba'][-1]:.1e} | {per_seq['bg'][-1]:.1e} |"
        )

    med = {k: float(np.median(v)) for k, v in per_seq.items()}
    tuned = {
        "sigma_a": round2(max(DATASHEET["accel_noise_density"], med["a"])),
        "sigma_g": round2(max(DATASHEET["gyro_noise_density"], med["g"])),
        "sigma_ba": yaml_noise.sigma_ba,
        "sigma_bg": yaml_noise.sigma_bg,
    }
    lines = [
        "| sequence | residual span [s] | accel σ(τ)√τ at τ = 0.1 / 1 / 10 s [m/s²/√Hz] | accel σ(1 s) x / y / z | "
        "gyro σ(τ)√τ at 0.1 / 1 / 10 s [rad/s/√Hz] | gyro σ(1 s) x / y / z | GT b_a random walk [m/s³/√Hz] | "
        "GT b_g random walk [rad/s²/√Hz] |",
        "|---|---|---|---|---|---|---|---|",
        *rows,
        "",
        "| | σ_a [m/s²/√Hz] | σ_g [rad/s/√Hz] | σ_ba [m/s³/√Hz] | σ_bg [rad/s²/√Hz] |",
        "|---|---|---|---|---|",
        f"| `sensor.yaml` (E4, untuned) | {yaml_noise.sigma_a:.3g} | {yaml_noise.sigma_g:.4g} | {yaml_noise.sigma_ba:.3g} | "
        f"{yaml_noise.sigma_bg:.4g} |",
        f"| ADIS16448 datasheet | {DATASHEET['accel_noise_density']:.3g} (0.23 mg/√Hz) | "
        f"{DATASHEET['gyro_noise_density']:.3g} (0.0135 °/s/√Hz) | not given | not given |",
        f"| ground-truth residual, median of 5 | {med['a']:.3g} | {med['g']:.3g} | {med['ba']:.2g} | {med['bg']:.2g} |",
        f"| **tuned** (`configs/euroc_tuned.yaml`) | **{tuned['sigma_a']:.2g}** ({tuned['sigma_a'] / yaml_noise.sigma_a:.1f}×) | "
        f"**{tuned['sigma_g']:.2g}** ({tuned['sigma_g'] / yaml_noise.sigma_g:.1f}×) | {tuned['sigma_ba']:.3g} (kept) | "
        f"{tuned['sigma_bg']:.4g} (kept) |",
    ]
    table = "\n".join(lines)
    print(table)

    have = {k: float(v) for k, v in tuned_cfg["imu_noise"].items()}
    if have != tuned:
        raise SystemExit(f"configs/euroc_tuned.yaml imu_noise is {have}; the rule gives {tuned}")
    print("\nconfigs/euroc_tuned.yaml matches the rule")
    if args.write_results:
        replace_marked(args.write_results, {"tuning": table})


if __name__ == "__main__":
    main()
