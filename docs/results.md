# Results

Every number here says which simulator stream produced it (conventions §7).
Regenerate with the command given in each section.

## E1: simulator and IMU dead reckoning

Code: `python/navekf_py/` (`sim.py`, `propagate.py`, `so3.py`). Tests: `pytest` (53 tests, ~3 s on an M4 Air).

### Exactness and convergence

| Check | Stream | Setup | Result | Required |
|---|---|---|---|---|
| Noise-free DR vs `q, v, p_ref` | consistent | figure-8, 60 s at 200 Hz (12 001 samples) | max errors: `p` 1.7e-11 m, `v` 6.3e-13 m/s, `q` 3.3e-14 rad | < 1e-9 |
| `p_ref` (§6 recursion) vs analytic `p` | consistent | same | 3.7e-6 m | (trapezoid error, for reference) |
| Noise-free DR vs analytic truth, max ‖δp‖ over 30 s | analytic | 100 / 200 / 400 Hz | 0.177 / 0.088 / 0.044 m, fitted slope **1.00** in `dt` | O(dt) |

`tests/test_propagate.py::test_consistent_stream_dead_reckoning_is_exact`,
`::test_analytic_stream_error_is_first_order`.

### Drift laws (derivation §7)

Still, level IMU, 60 s at 100 Hz, **100 Monte Carlo runs per source**, one source
on at a time, run `i` seeded with `0 + i`. The error is the per-axis horizontal
RMS position error. Biases are constant per run, drawn `N(0, value²)` per axis.

![E1 drift](figures/e1_drift.png)

| source | value | RMS/theory at 10 s | at 60 s | min–max (t ≥ 1 s) | fitted slope | theory |
|---|---|---|---|---|---|---|
| accel white noise `σ_a` | 2e-3 m/s²/√Hz | 1.042 | 1.039 | 0.965–1.055 | 1.512 | 1.5 |
| accel bias `b_a` | 1e-2 m/s² | 0.983 | 0.983 | 0.983–0.983 | 2.000 | 2.0 |
| gyro white noise `σ_g` | 1.7e-4 rad/s/√Hz | 1.022 | 1.107 | 1.004–1.132 | 2.485 | 2.5 |
| gyro bias `b_g` | 5e-4 rad/s | 0.982 | 0.983 | 0.969–0.983 | 3.003 | 3.0 |

All ratios are inside the ±20% sampling band (at 100 runs one point's 1σ is
about 7%), and all slopes are within 0.02 of theory. The bias rows have a
constant ratio because their error is deterministic given the drawn bias:
0.983 is just the sample RMS of the 200 drawn values per axis. The gyro-bias
ratio dips below that at small `t` (0.969 at 1 s) because the start-of-step
hold lags the growing tilt. The discrete sums give `⅙ g b t³ (1 − ~1.5 dt/t)`,
which is −1.5% at `t = 1 s` and 100 Hz. The tests (`tests/test_drift.py`) assert ratio ∈ [0.8, 1.2] for
`t ≥ 1 s` and slope within ±0.1.

Regenerate: `python scripts/plot_drift.py` (~2 s).

## E2: Python ESKF, position updates, NEES/NIS consistency

Code: `python/navekf_py/eskf.py` (filter, step order in its docstring), `consistency.py` (NEES/NIS,
batched Monte Carlo, χ² bands). Tests: `pytest` runs 80 tests in ~5 s (27 new in `test_eskf.py` and
`test_consistency.py`); `pytest -m slow` adds the multi-batch consistency test (6 batches × 50 runs, ~50 s). Choices: [`DECISIONS.md`](DECISIONS.md).

### Exactness and Jacobians

| Check | Result |
|---|---|
| Noise-free filter, consistent stream, 20 s, 10 Hz fixes from `p_ref + R l` with `l = [0.3, −0.2, 0.5]` m, updates on | max state error < 1e-9 at every step, max innovation < 1e-9, 201/201 fixes accepted |
| `(J(dt) − I)/dt → F`, with `J` the finite-difference Jacobian of the real §6 step through `⊞/⊖` | first order (error ratio 2.0 per halving); `‖Φ₁ − J‖` ratio 4.0 (`O(dt²)`) |
| `G[:, :6]` vs finite differences of the step w.r.t. the accel/gyro noise | within `5·dt` |
| `‖Φ − expm(F dt)‖`, `‖Q_d − Q_d^{VL}‖` | first order `O(dt²)`, second order `O(dt³)`; Van Loan = `expm` to 1e-13 and = Simpson quadrature to 1e-9 |
| `H` (lever arm ≠ 0) vs finite differences | 1e-9 |
| Reset `G_r` vs finite differences of `(x̂ ⊞ (δx̂ + ε)) ⊖ (x̂ ⊞ δx̂)`, `δθ̂` up to 0.25 rad | 1e-9; the identity reset is off by ≈ ½‖δθ̂‖, Solà's `I − ½[δθ̂]×` by `O(θ²)` |
| Batched filter (2 runs) vs two single-run filters | state 1e-12, `P` rel. 1e-10 |
| Static init, E1's 5 s still segment with noise and `b_g = [1, −2, 0.5]e-3` | roll/pitch < 2e-3 rad, `b_g` < 4e-4 rad/s; on a tilted still IMU (white noise only), within 5σ of the averaging noise |
| Gate | a 20 m outlier gives NIS > 100 and is rejected (state and `P` untouched, logged); no outliers: 1.02% rejected |

### Consistency (the headline)

Figure-8, 120 s at 200 Hz, 10 Hz GPS (σ = 1 m), **30 s dropout at [60, 90) s**
(`configs/e2_consistency.yaml`), **consistent stream**, **50 runs**, seeds 0–49, first-order
discretization, `J_r` reset, honest `P₀` (initial error drawn from it), NIS gate at 11.345. NEES on the 10 Hz
grid (posterior). 6 s on an M4 Air.

![E2 NEES/NIS](figures/e2_nees_nis.png)

| | time-average | 95% band (N = 50) | time inside band |
|---|---|---|---|
| NEES (15) | **15.75** | [13.52, 16.56] | **76%** |
| NIS (3) | **3.00** | [2.36, 3.72] | **95%** |

The table above is **one batch** (seed 0), which happens to be a low one. The NIS is right on. The NEES
time-average is inside its band, but this batch sits above the band for long stretches between 10 and 60 s.

**The right statistic is the share of time in band averaged over independent batches.** The band is per
time step, so a consistent filter spends 95% of the time inside it *in expectation*, however correlated
the errors are over time. Correlation (bias and attitude errors last tens of seconds) only widens the
spread between batches; it can't lower the expected share. So one batch's 76% says little either way, and
this correlation doesn't excuse a low average. Measured on 12 fresh batches (600 runs, seeds 10000–10599,
`scripts/check_nees_coverage.py`, ~3 min):

| 12 batches × 50 runs | NEES mean | NEES time in band (expected 95%) | batch range | NIS mean | NIS time in band |
|---|---|---|---|---|---|
| **gate off** (the model under test) | 15.255 ± 0.066 | **96.5% ± 0.9%** | 91–100% | 3.005 ± 0.004 | 94.9% ± 0.2% |
| gate on (11.345) | 15.511 ± 0.067 | 91.8% ± 2.0% | 81–99% | 3.028 ± 0.012 | 94.4% ± 0.3% |

(± is one standard error over batches.) **With the gate off, the E2 bands hold on average: the filter passes.**
Two caveats, both small:

1. **A real NEES excess of about 1.7% remains with the gate off** (15.255 is 3.9 standard errors above 15, and
   it is largest at 10–60 s: 15.37 ± 0.08). A 50-run band is ±10% wide, so it passes there, but a 500-run
   band (±3%) is tight enough to show it, which is why the pooled table below reads only 81%. The cause
   isn't established; EKF linearization is the usual suspect.
2. **The 99% gate adds about 1.7% more** (15.51 vs 15.26), because rejecting the largest 1% of innovations
   leaves exactly those errors uncorrected. Earlier 500-run comparison, seeds 0–499, paired:

| pooled over 500 runs (10 batches) | NEES mean | band (N = 500) | time in band | NIS mean | band | time in band |
|---|---|---|---|---|---|---|
| gate on (11.345) | 15.35 | [14.52, 15.48] | 67% | 3.03 | [2.79, 3.22] | 93% |
| gate off | **15.08** | [14.52, 15.48] | 81% | **3.005** | [2.79, 3.22] | 95% |

That 500-run set put the gate-off NEES 0.5% above 15; the 600 fresh runs above put it at 1.7%. The gate costs
about 2% of NEES in both. **Gate lock-out:** in 2 of the 500 gated runs (batch
5, seeds 266 and 269) the first fix after the outage failed the gate. Every later fix then failed too (≈310
rejections each, never recovering), because the gate re-tests a large, persistent error against a
covariance that grows no faster. That is the expected ~1%-per-outage hazard of a hard gate, and an E5 (fault injection) item
(e.g. re-open after N consecutive rejections, or a wider gate on the first fix after an outage).

Per-state view (500 runs, gate on, mean of `e²/σ²` by phase): every component is between 0.81 and 1.15.
Position and velocity read 1.03–1.06 with fixes and 1.09–1.13 during the outage. Yaw and `b_gz` read
0.81–0.88 during the outage (pessimistic), and 0.91–0.92 after it. That diagnostic was a one-off script
(not in `run_consistency.py`).

### GPS outage

![E2 outage](figures/e2_outage.png)

| time since last fix | RMS error E / N / U [m] | filter σ E / N / U [m] (run mean) | runs inside ±3σ, all axes | mean NEES |
|---|---|---|---|---|
| 0 s | 0.28 / 0.26 / 0.20 | 0.25 / 0.24 / 0.21 | 100% | 16.4 |
| 10 s | 1.97 / 2.14 / 1.18 | 1.70 / 1.93 / 1.14 | 100% | 15.7 |
| 20 s | 6.29 / 6.07 / 3.22 | 5.19 / 5.32 / 3.16 | 98% | 15.6 |
| 30 s | 13.59 / 11.64 / 6.55 | 10.77 / 10.84 / 6.54 | 96% | 14.5 |

The error grows roughly as `t²–t³` (tilt and accel bias, derivation §7), to ~11–14 m horizontal RMS after
30 s, and the filter's 3σ envelope contains 96% of the runs. The vertical σ is exact. Horizontally the
filter is **slightly optimistic in this batch** (σ 10.8 m vs RMS 13.6 m east). Over 500 gate-off runs the
ratio `e²/σ²` at 30 s is 1.16 / 1.08 / 1.10, i.e. about 5% in σ, 2–3 standard errors. The mean NEES over
all 15 states stays at 14.5–16, because yaw and `b_gz` are pessimistic at the same time. Once fixes return
at 90 s, the run-averaged NIS is back inside its band within a few fixes.

### Ablations (does it change NEES?)

Same 50 runs (seeds 0–49), paired. "max |ΔNEES|" is the largest difference of the run-averaged NEES from
the baseline at any time.

| variant | NEES mean | NEES in band | NEES mean t < 10 s | NEES max | NIS mean | NIS in band | rejected | max \|ΔNEES\| | time |
|---|---|---|---|---|---|---|---|---|---|
| **baseline**: first-order, `J_r` reset, honest `P₀` | 15.75 | 76% | 15.5 | 18.3 | 3.00 | 95% | 1.02% | – | 7 s |
| second-order `Φ`, `Q_d` | 15.75 | 76% | 15.5 | 18.3 | 3.00 | 95% | 1.02% | 0.016 | 9 s |
| Van Loan (exact `Φ`, `Q_d`) | 15.75 | 76% | 15.5 | 18.3 | 3.00 | 95% | 1.02% | 0.016 | 24 s |
| identity reset (`G_r = I`) | 15.71 | 79% | 15.4 | 18.2 | 3.00 | 95% | 1.10% | 0.24 | 7 s |
| NIS gate off | 15.48 | 85% | 15.3 | 17.8 | 2.99 | 95% | 0% | 0.60 | 7 s |
| overconfident `P₀` (filter starts at `P₀/100`, σ/10) | 469 | 0% | 1131 | 1520 | 133.5 | 0% | 54.7% | 1.5e3 | 7 s |
| analytic IMU stream (integrator error unmodeled) | 15.83 | 72% | 15.5 | 18.4 | 3.00 | 95% | 1.04% | 0.52 | 8 s |

- **Discretization: no.** At 200 Hz, second order and Van Loan change the run-averaged NEES by at most
  0.016, against a band ±1.5 wide. They are indistinguishable from each other, so the first-order `Φ` is what
  differs, and it doesn't matter. Van Loan costs 3.5× the time.
- **`J_r` vs identity reset: no, within noise.** At most 0.24 at any instant, and no change in the average
  (15.71 vs 15.75). In run 0 the injected `‖δθ̂‖` has a median of 1.5e-3 rad (max 1.7e-2) at 10–60 s and
  3.5e-3 rad (max 1.2e-2) while yaw converges at 1–10 s. So `J_r − I ≈ ½[δθ̂]×` is 1e-3 to 1e-2, which is
  too small to show up against a 15-dim NEES at N = 50.
- **Overconfident `P₀`: yes, badly.** NEES averages 469 over the run and peaks at 1520. The first fixes are judged against a
  0.2 m position σ, so the gate rejects 55% of all fixes, many of them good, while the error sits outside
  the covariance. NEES reaches 1500. This is the gate lock-out above, made systematic. An honest `P₀` (or
  no gate during start-up) is required.
- **Analytic stream: barely.** The O(dt) integrator error (9 cm over 30 s of dead reckoning at 200 Hz, E1)
  is unmodeled but small against the noise. It shifts NEES by at most 0.5 and the average by 0.08.

Regenerate: `python scripts/run_consistency.py` (~4 min with the 10-batch study; `--batches 0 --no-ablations`
for the figures only, ~7 s).

## E3: C++20/Eigen port

The C++ filter (`include/navekf`, `src`) reproduces the Python filter at every IMU step and every update.

### Parity with Python

`run_dataset --parity` against Python's per-step output (`tests/test_cpp_parity.py`, `pytest -s` prints this table's
numbers). Compared on every row: all 16 state numbers with `q` raw (no sign fix), the 120 upper-triangle entries of `P`,
NIS, timestamps, row kinds and each gate decision. Limit: 1e-9. All gate decisions match exactly.

| scenario | stream | rows | updates | rejected | max \|Δstate\| | max \|ΔP\| | max \|ΔNIS\| |
|---|---|---|---|---|---|---|---|
| noise-free 20 s golden | consistent | 4201 | 201 | 0 | 3.6e-15 | 1.5e-16 | 4.3e-28 |
| noisy 40 s, 10 s dropout, 3 outliers | consistent | 8301 | 301 | 7 | 5.6e-14 | 1.1e-13 | 3.5e-14 |
| post-outage lock-out, 10 s | consistent | 2081 | 81 | 51 | 1.8e-15 | 3.6e-15 | 1.1e-13 |
| first order, `J_r` reset, 10 s | analytic | 2101 | 101 | 3 | 6.1e-16 | 8.3e-17 | 1.8e-15 |
| first order, identity reset | analytic | 2101 | 101 | 3 | 8.9e-16 | 5.6e-17 | 2.2e-15 |
| second order, `J_r` reset | analytic | 2101 | 101 | 3 | 1.8e-15 | 8.3e-17 | 3.6e-15 |
| second order, identity reset | analytic | 2101 | 101 | 3 | 4.4e-16 | 8.3e-17 | 1.8e-15 |
| Van Loan, `J_r` reset | analytic | 2101 | 101 | 3 | 1.2e-14 | 2.1e-15 | 1.8e-12 |
| Van Loan, identity reset | analytic | 2101 | 101 | 3 | 1.8e-14 | 3.2e-15 | 3.2e-12 |
| gate off | analytic | 2101 | 101 | 0 | 2.2e-16 | 8.3e-17 | 3.6e-15 |

Measured on the AppleClang RelWithDebInfo build; the Release (`-O3`) and ASan+UBSan builds also pass the same 12 pytest
tests. The check can fail: running C++ with the `J_r` reset changed to identity, the discretization changed to second
order, the gate off, or `g` raised by 1e-9 gives state differences of 4.6e-5, 3.5e-4, 1.1 and 3.5e-9 m against the
same Python log. Python used numpy 2.5.4 with Accelerate.

### Cost per step

Median of 20 repetitions of `navekf_bench`, each at least 0.05 s, in µs:

| operation | µs (median) | CV | heap allocations |
|---|---|---|---|
| propagate, first order | **1.21** | 0.2% | 0 |
| propagate, second order | 2.16 | 0.2% | 0 |
| propagate, Van Loan (30×30 expm) | 11.5 | 0.2% | 0 |
| update, accepted (Joseph + injection + reset) | **1.86** | 0.3% | 0 |
| update, rejected by the gate | 0.226 | 0.3% | 0 |

Conditions: Apple M4 MacBook Air (fanless, 16 GB), macOS 26.2, on **AC power** (`pmset -g batt` before and after, charging at 67%),
no thermal warnings recorded, load average about 5 from the desktop app and other open sessions. AppleClang 17.0.0,
`-O3 -DNDEBUG -std=c++20 -ffp-contract=off`, no `-march` flag, Eigen 3.4.0 with its NEON code paths. Two full runs agreed within
1% (the first had a load average near 10). The reset every 1024 iterations that keeps `P` bounded is inside the timed loop.
At 200 Hz IMU with 10 Hz GPS the first-order filter uses about 0.03% of one core.

### Other checks

- GoogleTest: 55 tests (46 filter + 9 no-heap) with `-Wall -Wextra -Wpedantic -Wconversion -Wshadow -Werror` on AppleClang, and under
  ASan+UBSan. They need no Python.
- `tests/cpp/test_no_alloc.cpp` shows no heap allocation in `propagate`, `update_position`, `inject_and_reset` or `run`, for each
  discretization and reset, including the rejection path.

Regenerate:

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo && cmake --build build
ctest --test-dir build
pytest -s tests/test_cpp_parity.py
cmake -S . -B build-release -G Ninja -DCMAKE_BUILD_TYPE=Release -DNAVEKF_BUILD_TESTS=OFF && cmake --build build-release
build-release/navekf_bench --benchmark_repetitions=20 --benchmark_report_aggregates_only=true --benchmark_min_time=0.05s
```

## E4: EuRoC machine hall

Five machine-hall sequences, real ADIS16448 IMU at 200 Hz (`configs/euroc.yaml`, data in [`data.md`](data.md)). **The position fixes are synthesized** from the
ground truth plus seeded white noise (10 Hz, σ = 0.10 m per axis). EuRoC has no real position sensor to fuse. So ATE *with* fixes
largely reflects the noise we injected, and is not a measure of real-world positioning; **the outage drift is the informative result.** The IMU noise densities are the
`sensor.yaml` values, **untuned** (tuning is E5). The filter is the C++ one for all runs; one sequence is also checked against Python, below.

### What the data turned out to be

<!-- e4:tables:data:start -->
| sequence | IMU [s] | GT starts after IMU [s] | begins still | still used [s] | filter runs [s] | tilt correction [°] | gravity tilt of GT frame [°] | implied g |
|---|---|---|---|---|---|---|---|---|
| MH_01_easy | 184.1 | 1.08 | no | 22.0–30.0 | 153.0 | 0.89 | 0.001 | 9.8082 |
| MH_02_easy | 152.0 | 0.90 | no | 27.5–29.5 | 121.4 | 0.89 | 0.002 | 9.8086 |
| MH_03_medium | 135.0 | 2.39 | no | 10.5–13.0 | 120.9 | 0.79 | 0.004 | 9.8078 |
| MH_04_difficult | 101.6 | 1.67 | no | 12.5–14.5 | 85.9 | 0.82 | 0.002 | 9.8082 |
| MH_05_difficult | 113.6 | 1.40 | yes | 0.0–3.0 | 109.5 | 0.71 | 0.001 | 9.8082 |
<!-- e4:tables:data:end -->

Checked rather than assumed (columns above from `data_report`, rerun by `run_euroc.py`):

- **Timestamps:** no duplicates, no gaps (IMU `dt` 4.999936–5.000192 ms in all five). Ground truth starts 0.9–2.4 s after the IMU and ends about 1.1 s before it. Its timestamps sit on IMU timestamps to within 256 ns (rounding), so no split-step was needed; fixes are made at IMU timestamps.
- **Extrinsics:** `T_BS` is the identity in both `sensor.yaml` files. Fitting a rotation between the gyro and the ground-truth body rate gives under 0.01° in every sequence. A one-off regression of the specific-force residual on `ω̇×`/`ω×ω×` (not in the pipeline) gives a lever arm of at most 4 mm. The filter's body frame is the IMU frame; **its x axis points roughly up, so the body is not FLU** and ZYX roll/pitch would sit near −90°.
- **Ground-truth frame:** z is gravity-aligned. Averaged over each sequence, the gravity implied by `dv/dt − R(a_m − b_a)` tilts 0.001–0.004° from −z, with magnitude 9.808 (the config keeps 9.81; the filter absorbs the rest in `b_a`).
- **Ground truth is not independent of the IMU.** It is a batch solution over Leica positions and this same IMU, and its attitude comes from these gyros (the file says so). Attitude and bias comparisons against it are therefore not independent checks.
- **Stillness** is measured on the IMU alone (every 0.5 s window with per-axis accel std < 0.1 m/s² and gyro std < 0.01 rad/s, at least 1 s). **Only MH_05 begins still.** MH_01–MH_04 are moving or shaken at the start. Rather than guess a start state, the filter starts at the end of the first still segment that ends inside ground-truth coverage, which discards the first 3–30 s of each sequence (column "still used").

Initialization (design B2): tilt from the averaged specific force, heading from ground truth, using the smallest rotation that puts measured gravity on +z (no Euler angles; see the x-up note). `b_g` is the still gyro mean and `b_a = 0`, `v = 0`, with `p` drawn from ground truth with the fix noise. The tilt correction of 0.7–0.9° is about what an uncompensated 0.14 m/s² accel bias produces. `P₀` is `static_init_P0`, with `σ_ba0 = 0.1`, `σ_bg0 = 2e-3` rad/s and `σ_yaw = 0.02` rad; the gyro-bias value is widened from the averaging noise because the still gyro means differ from the ground-truth batch biases by up to 1.4e-3 rad/s. All of these were fixed before any filter run; `σ_yaw` is a guess, because ground-truth attitude accuracy is unpublished.

### Accuracy with fixes (no outage)

**ATE, SE(3) aligned** is evo's Umeyama-aligned RMSE (`evo_ape -a`). **ATE, no alignment** is the raw RMSE in the EuRoC frame, which is meaningful here because the fixes are in that frame.

<!-- e4:tables:accuracy:start -->
| sequence | ATE, SE(3) aligned [m] | ATE, no alignment [m] | RPE trans (1 s) [m] | RPE rot (1 s) [°] | fixes | rejected | mean NIS |
|---|---|---|---|---|---|---|---|
| MH_01_easy | 0.089 | 0.092 | 0.080 | 0.639 | 1530 | 33 | 3.54 |
| MH_02_easy | 0.082 | 0.084 | 0.071 | 0.525 | 1214 | 18 | 3.31 |
| MH_03_medium | 0.082 | 0.083 | 0.078 | 0.409 | 1209 | 19 | 3.29 |
| MH_04_difficult | 0.082 | 0.086 | 0.063 | 0.344 | 860 | 20 | 3.40 |
| MH_05_difficult | 0.089 | 0.091 | 0.076 | 0.447 | 1095 | 15 | 3.32 |
<!-- e4:tables:accuracy:end -->

The ATE is about 0.08–0.09 m against an injected per-axis fix noise of 0.10 m, and alignment changes it by at most 4 mm: both are what you expect when the fixes come from ground truth. **Mean NIS is a diagnostic, not a consistency claim.** It runs 3.3–3.5, above the 3 of a consistent filter, and 1.4–2.3% of fixes are rejected at the 1% gate. NEES is not reported: it needs truth for attitude and bias, ground truth is not independent of the IMU, and the true noise is unknown.

### Outages: position error against time since the last fix

Fixes are removed in `[start, start + D)` for D = 10, 30 and 60 s, one filter run per window. The first window starts 20 s after the filter and each later one follows after 5 s of fixes, with the last ending at least 5 s before ground truth stops. The windows follow only from the config (`outage_windows`), and the seeds are fixed.

**Leaving the envelope** was defined before looking at any outage error, and two measures are reported: the norm check (`‖e‖ > 3√tr P_pp`, the red dashed lines in the figure) and the stricter per-axis check (`|e_i| > 3σ_i` for any axis at any step). **Locked out** means the 99% gate never accepted another fix after the outage. The floor is §6 dead reckoning from ground truth with the ground-truth biases, so no filter state is involved; it is the error against this ground truth that this IMU and integrator give with a perfect start.

<!-- e4:tables:outages:start -->
| sequence | outage [s] | windows | end error, median [m] | end error, max [m] | 3σ radius at end, median [m] | floor (from truth, no filter), median [m] | left ‖e‖ envelope | left per-axis 3σ | locked out |
|---|---|---|---|---|---|---|---|---|---|
| MH_01_easy | 10 | 8 | 3.37 | 7.77 | 3.59 | 1.17 | 3/8 | 7/8 | 5/8 |
| MH_01_easy | 30 | 3 | 55.23 | 82.36 | 41.57 | 15.05 | 3/3 | 3/3 | 3/3 |
| MH_01_easy | 60 | 2 | 351.67 | 519.10 | 380.53 | 131.12 | 1/2 | 2/2 | 2/2 |
| MH_02_easy | 10 | 6 | 2.84 | 5.45 | 3.77 | 0.61 | 2/6 | 5/6 | 2/6 |
| MH_02_easy | 30 | 2 | 37.45 | 56.28 | 45.08 | 6.79 | 1/2 | 1/2 | 1/2 |
| MH_02_easy | 60 | 1 | 293.71 | 293.71 | 265.63 | 47.05 | 1/1 | 1/1 | 1/1 |
| MH_03_medium | 10 | 6 | 3.00 | 4.03 | 3.76 | 1.17 | 0/6 | 3/6 | 2/6 |
| MH_03_medium | 30 | 2 | 30.76 | 34.77 | 45.84 | 9.36 | 0/2 | 1/2 | 0/2 |
| MH_03_medium | 60 | 1 | 152.82 | 152.82 | 235.84 | 28.60 | 0/1 | 0/1 | 0/1 |
| MH_04_difficult | 10 | 4 | 4.12 | 5.13 | 4.24 | 0.87 | 2/4 | 3/4 | 3/4 |
| MH_04_difficult | 30 | 1 | 49.83 | 49.83 | 54.63 | 13.27 | 0/1 | 1/1 | 1/1 |
| MH_04_difficult | 60 | 1 | 350.00 | 350.00 | 300.82 | 61.32 | 1/1 | 1/1 | 1/1 |
| MH_05_difficult | 10 | 5 | 3.36 | 6.35 | 4.41 | 0.76 | 2/5 | 4/5 | 0/5 |
| MH_05_difficult | 30 | 2 | 58.29 | 74.46 | 63.44 | 13.84 | 1/2 | 2/2 | 2/2 |
| MH_05_difficult | 60 | 1 | 341.98 | 341.98 | 309.49 | 76.01 | 1/1 | 1/1 | 1/1 |
<!-- e4:tables:outages:end -->

![Outage drift](figures/e4_outage_drift.png)

**Result (fix-noise seed 0; the next section gives the spread over 10 seeds).** Over the 45 windows, the error left the per-axis envelope in 22 of 29 windows for 10 s, 8 of 10 for 30 s and 5 of 6 for 60 s (norm check: 9/29, 5/10, 4/6). **The filter is overconfident during outages on this data, without tuning.** Across all windows the median final error is 3.3 m after 10 s, 48 m after 30 s and 318 m after 60 s (153–519 m at 60 s), far outside the room, as expected for a MEMS IMU dead-reckoning for a minute. After 24 of the 45 outages the gate rejected every later fix for the rest of the run. Post-outage lock-out already showed up rarely in E2 (2 of 500 runs); on this data it is common and needs its own fix (a re-acquisition rule).

### How much the fix-noise seed matters

Everything above uses one draw of the fix noise (seed 0). All 45 outage runs were repeated under 10 seeds (`fixes.seed + 100·j`), with the windows, config and the number of seeds fixed before running them. Seed 0 is the baseline and reproduces it exactly. For each seed, the end-error statistic is the median over the row's windows; the exit and lock-out statistics are counts of windows.

<!-- e4:tables:spread:start -->
| sequence | outage [s] | windows | end error, median over windows: seed 0 / median over seeds [m] | range over seeds [m] | left per-axis 3σ: seed 0 / median / range | left ‖e‖ envelope: seed 0 / median / range | locked out: seed 0 / median / range |
|---|---|---|---|---|---|---|---|
| **all** | 10 | 29 | 3.3 / 3.3 | 2.9–3.6 | 22 / 23.0 / 22–26 | 9 / 11.0 / 8–13 | 12 / 12.5 / 10–16 |
| **all** | 30 | 10 | 48.1 / 48.4 | 45.5–53.9 | 8 / 9.0 / 8–9 | 5 / 6.0 / 5–8 | 7 / 7.0 / 6–8 |
| **all** | 60 | 6 | 317.8 / 317.3 | 300.8–338.8 | 5 / 6.0 / 5–6 | 4 / 4.0 / 3–6 | 5 / 5.0 / 4–5 |
| MH_01_easy | 10 | 8 | 3.4 / 3.3 | 2.8–3.6 | 7 / 6.0 / 4–8 | 3 / 3.0 / 2–4 | 5 / 5.0 / 4–6 |
| MH_01_easy | 30 | 3 | 55.2 / 58.3 | 55.2–64.7 | 3 / 3.0 / 3–3 | 3 / 3.0 / 2–3 | 3 / 3.0 / 3–3 |
| MH_01_easy | 60 | 2 | 351.7 / 330.8 | 301.8–356.1 | 2 / 2.0 / 2–2 | 1 / 1.0 / 1–2 | 2 / 2.0 / 1–2 |
| MH_02_easy | 10 | 6 | 2.8 / 2.7 | 2.3–3.3 | 5 / 5.0 / 4–6 | 2 / 2.0 / 1–3 | 2 / 2.0 / 1–2 |
| MH_02_easy | 30 | 2 | 37.5 / 38.2 | 35.9–44.5 | 1 / 1.0 / 1–2 | 1 / 1.0 / 1–1 | 1 / 1.0 / 1–1 |
| MH_02_easy | 60 | 1 | 293.7 / 313.4 | 282.2–345.1 | 1 / 1.0 / 1–1 | 1 / 1.0 / 1–1 | 1 / 1.0 / 1–1 |
| MH_03_medium | 10 | 6 | 3.0 / 3.2 | 2.7–3.5 | 3 / 4.0 / 3–5 | 0 / 2.5 / 0–4 | 2 / 2.0 / 2–3 |
| MH_03_medium | 30 | 2 | 30.8 / 30.8 | 23.9–35.1 | 1 / 2.0 / 1–2 | 0 / 1.0 / 0–1 | 0 / 0.0 / 0–1 |
| MH_03_medium | 60 | 1 | 152.8 / 144.2 | 104.0–152.8 | 0 / 1.0 / 0–1 | 0 / 0.0 / 0–1 | 0 / 0.0 / 0–0 |
| MH_04_difficult | 10 | 4 | 4.1 / 4.1 | 3.9–4.7 | 3 / 3.5 / 3–4 | 2 / 1.0 / 1–3 | 3 / 3.0 / 2–3 |
| MH_04_difficult | 30 | 1 | 49.8 / 44.9 | 43.1–51.6 | 1 / 1.0 / 1–1 | 0 / 0.0 / 0–1 | 1 / 1.0 / 1–1 |
| MH_04_difficult | 60 | 1 | 350.0 / 321.3 | 302.8–363.0 | 1 / 1.0 / 1–1 | 1 / 1.0 / 1–1 | 1 / 1.0 / 1–1 |
| MH_05_difficult | 10 | 5 | 3.4 / 3.1 | 2.8–3.4 | 4 / 4.5 / 4–5 | 2 / 2.0 / 1–2 | 0 / 1.0 / 0–3 |
| MH_05_difficult | 30 | 2 | 58.3 / 63.5 | 50.5–69.6 | 2 / 2.0 / 1–2 | 1 / 1.0 / 1–2 | 2 / 2.0 / 1–2 |
| MH_05_difficult | 60 | 1 | 342.0 / 371.6 | 294.7–401.4 | 1 / 1.0 / 1–1 | 1 / 1.0 / 0–1 | 1 / 1.0 / 1–1 |
<!-- e4:tables:spread:end -->

**The pooled result does not depend on the seed.** Over the 10 seeds, the median end error stays within 2.9–3.6 m at 10 s, 45.5–53.9 m at 30 s and 300.8–338.8 m at 60 s. Of the 45 windows, 35–41 leave the per-axis envelope (81%, 86% and 93% of the 10, 30 and 60 s windows on average), 18–25 leave the norm envelope and 21–28 end locked out. Seed 0 is at the favorable end of the exit counts (35 and 18), so the seed-0 summary above slightly understates how often the envelope is left.

**A single sequence does depend on it.** MH_03's 60 s drift ranges from 104 to 153 m, with seed 0 at the top, and its 10 s norm exits range from 0 to 4 of 6. Quote the pooled numbers with their range, not one sequence from one seed.

**What this spread covers:** only the fix noise and the initial-position draw change. The IMU recordings, the five flights and the windows do not, and windows within a sequence share data, so this is not a confidence interval for a different flight.

### Why the error leaves the envelope

From `scripts/diagnose_euroc.py`:

1. **The process noise is far too small for a flying rotorcraft.** In flight, the amplitude spectral density in the 5–40 Hz band is about 0.07 m/s²/√Hz for the accelerometer and 5–7e-3 rad/s/√Hz for the gyro, **roughly 30–40× the `sensor.yaml` values**; even still it is about 2–4×. The datasheet densities describe a quiet bench, not a vibrating airframe. This is the unmodelled term; the filter is told the IMU is far better than it really is.
2. **That understated noise makes the filter's state errors larger than its sigmas when the outage starts.** At the last fix before each of the 45 outages, the worst-axis error in velocity, attitude, accel bias and gyro bias, against ground truth and in the filter's own σ, has a median of 2.3–2.7 and reaches 7.5. (Ground truth is not independent of the IMU, so this is a diagnostic.)
3. **A one-time diagnostic with the white-noise densities multiplied by 30** (MH_01 and MH_03 only, same seeds and windows, not part of the reported results) removes every envelope exit and lock-out and brings mean NIS to 2.8–2.9 and rejection to 0.8–1.0%. The drift itself does not improve, and at that scale the 3σ radius is 4–9× the error, so ×30 overshoots. The noise model explains the *overconfidence*, not the *drift*.
4. **Drift has a floor that no filter state can remove.** Even started from ground truth, dead reckoning reaches a median of 1.0, 11.8 and 69 m at 10, 30 and 60 s. A midpoint integrator barely changes it (0.9, 10.7, 63 m), so integrator order is not the cause. Using ground-truth attitude cuts it to 0.6, 3.2 and 10 m, so **most of the floor is attitude error from integrating the gyro**, though the ground truth used for that comparison shares the gyro. Filter-state error adds the rest (median 3.3, 48, 318 m starting from the filter's state).

What is not established: how much of the in-flight spectrum is true vibration against real motion, and how the excess noise maps into filter gains. Those belong to E5 (Allan variance and tuning); no noise value was changed for the numbers reported above.

### Python against C++

<!-- e4:tables:parity:start -->
Parity on MH_01_easy (all 32127 log rows of the full-fix run and all rows of one 30 s outage run):

| run | rows | max \|Δstate\| | max \|ΔP\| | max \|ΔP\| / max \|P\| | max \|ΔNIS\| | gate rejections |
|---|---|---|---|---|---|---|
| full | 32127 | 2.58e-13 | 4.76e-16 | 4.72e-14 | 1.18e-11 | 33 |
| outage_30s | 31827 | 1.23e-10 | 2.18e-08 | 4.32e-14 | 2.78e-12 | 1031 |
<!-- e4:tables:parity:end -->

Regenerate (the release binary from the E3 commands; `~40 s` without `--seed-spread`; `evo` needed for the table):

```bash
python -I scripts/run_euroc.py --seed-spread --write-results docs/results.md   # tables (spread included), figure, TUM files under results/euroc/; a few minutes
python -I scripts/diagnose_euroc.py                              # the diagnostics above
python -I scripts/run_euroc.py --sequences MH_01_easy MH_03_medium --scale-imu-white 30 --out results/euroc_diag   # the diagnostic
```

## E5: noise tuning, re-acquisition, fault injection

E4 left two problems: with the `sensor.yaml` noise the filter is overconfident during outages, and after 21–28 of the 45
outages the 99% gate rejects every later fix (lock-out). E5 tunes the noise, adds a re-acquisition rule, and injects
faults to measure what the gate catches. Config: [`configs/e5.yaml`](../configs/e5.yaml),
[`configs/euroc_tuned.yaml`](../configs/euroc_tuned.yaml). As in E4, **the EuRoC fixes are synthesized** from ground
truth (10 Hz, σ = 0.10 m).

### Allan deviation, checked on the simulator

`python/navekf_py/allan.py` computes the overlapping Allan deviation and reads the white-noise density `N` from the
τ^−½ slope (at τ = 1 s) and the bias random walk `K` from the τ^+½ slope (`σ = K√(τ/3)`, read at τ = 3 s). On the
simulator both are known:

<!-- e5:tables:allan:start -->
4 h of simulated still IMU at 200 Hz, seed 0, densities of `configs/sim.yaml`. N is read at τ = 1 s on the fitted τ^−½ line, K at τ = 3 s on the fitted τ^+½ line.

| sensor | axis | N true | N recovered | error | τ range used [s] | K true | K recovered | error | τ range used [s] |
|---|---|---|---|---|---|---|---|---|---|
| accelerometer | x | 0.002 | 0.00201 | +0.5% | 0.005–0.33 | 0.003 | 0.00302 | +0.7% | 4.28–55.3 |
| accelerometer | y | 0.002 | 0.00201 | +0.6% | 0.005–0.33 | 0.003 | 0.00318 | +5.9% | 3.38–224 |
| accelerometer | z | 0.002 | 0.00201 | +0.5% | 0.005–0.33 | 0.003 | 0.00315 | +5.1% | 4.28–904 |
| gyroscope | x | 0.00017 | 0.00017 | +0.2% | 0.005–4.28 | 2e-05 | 1.95e-05 | -2.5% | 55.3–282 |
| gyroscope | y | 0.00017 | 0.000171 | +0.4% | 0.005–4.28 | 2e-05 | 1.93e-05 | -3.6% | 111–224 |
| gyroscope | z | 0.00017 | 0.00017 | +0.1% | 0.005–4.28 | 2e-05 | 1.92e-05 | -3.9% | 43.8–356 |
<!-- e5:tables:allan:end -->

![Allan deviation on the simulator](figures/e5_allan_sim.png)

`N` comes back within 0.6% on every axis. `K` comes back within 6%: the τ^+½ branch rests on a few long, highly
correlated clusters (only 4 h / τ independent samples), so its scatter is what the estimator allows, not a bias.
Unit tests (`tests/test_allan.py`) also check the cumulative-sum estimator against the cluster-average definition.

**No Allan result on EuRoC.** An Allan characterization needs the sensor still, for hours (the τ^+½ branch needs τ of
tens to hundreds of seconds). Only MH_05 begins still, for 3 s; in the others the longest still segment the filter
could use is 2–8 s, found 10–30 s into the recording (E4 data table). That supports nothing beyond τ ≈ 1 s and no random-walk estimate, so none is
claimed, and no other dataset was downloaded.

### Tuned noise: datasheet and ground-truth residuals

The tuned densities come from the ADIS16448 datasheet and from the residual of the IMU against ground truth in flight
(`scripts/tune_euroc_noise.py`): `r_g = ω_m − b_g − ω_GT`, `r_a = a_m − b_a − R_GTᵀ(v̇_GT + g e_z)`, over the span each
filter runs on. The residual is everything the filter must call noise when it is scored against this ground truth:
vibration, unmodelled motion and ground-truth error. Its Allan deviation is a convenient way to read its density at the
filter's time scale. It is **not** a sensor characterization: flight is not stationary, and ground-truth attitude is
estimated from these same gyros, so the gyro residual is a lower bound. The rule (fixed before any tuned filter run):
white density = max(datasheet, median over the five sequences of the axis-RMS residual Allan deviation at τ = 1 s);
bias random walks stay at `sensor.yaml`, because the ground-truth bias tracks imply even less and the datasheet gives none.

<!-- e5:tables:tuning:start -->
| sequence | residual span [s] | accel σ(τ)√τ at τ = 0.1 / 1 / 10 s [m/s²/√Hz] | accel σ(1 s) x / y / z | gyro σ(τ)√τ at 0.1 / 1 / 10 s [rad/s/√Hz] | gyro σ(1 s) x / y / z | GT b_a random walk [m/s³/√Hz] | GT b_g random walk [rad/s²/√Hz] |
|---|---|---|---|---|---|---|---|
| MH_01_easy | 153 | 0.013 / 0.024 / 0.027 | 0.028 / 0.012 / 0.028 | 7.66e-04 / 5.90e-04 / 5.00e-04 | 6.5e-04 / 5.6e-04 / 5.6e-04 | 4.1e-05 | 3.0e-06 |
| MH_02_easy | 121 | 0.012 / 0.021 / 0.018 | 0.024 / 0.012 / 0.025 | 7.50e-04 / 5.34e-04 / 3.54e-04 | 5.6e-04 / 5.3e-04 / 5.1e-04 | 1.5e-05 | 9.8e-07 |
| MH_03_medium | 121 | 0.023 / 0.034 / 0.022 | 0.034 / 0.029 / 0.040 | 1.09e-03 / 8.25e-04 / 4.00e-04 | 8.8e-04 / 7.8e-04 / 8.1e-04 | 3.4e-05 | 8.0e-07 |
| MH_04_difficult | 86 | 0.018 / 0.030 / 0.025 | 0.033 / 0.014 / 0.038 | 9.71e-04 / 6.41e-04 / 5.09e-04 | 7.0e-04 / 6.4e-04 / 5.8e-04 | 2.3e-05 | 6.7e-07 |
| MH_05_difficult | 109 | 0.016 / 0.030 / 0.026 | 0.037 / 0.019 / 0.032 | 8.40e-04 / 5.95e-04 / 4.37e-04 | 6.8e-04 / 5.5e-04 / 5.4e-04 | 2.8e-05 | 3.9e-07 |

| | σ_a [m/s²/√Hz] | σ_g [rad/s/√Hz] | σ_ba [m/s³/√Hz] | σ_bg [rad/s²/√Hz] |
|---|---|---|---|---|
| `sensor.yaml` (E4, untuned) | 0.002 | 0.0001697 | 0.003 | 1.939e-05 |
| ADIS16448 datasheet | 0.00226 (0.23 mg/√Hz) | 0.000236 (0.0135 °/s/√Hz) | not given | not given |
| ground-truth residual, median of 5 | 0.0302 | 0.000595 | 2.8e-05 | 8e-07 |
| **tuned** (`configs/euroc_tuned.yaml`) | **0.03** (15.0×) | **0.00059** (3.5×) | 0.003 (kept) | 1.939e-05 (kept) |
<!-- e5:tables:tuning:end -->

The accelerometer moves 15× and the gyro 3.5×. That is smaller than E4's ×30 diagnostic, which overshot, and smaller
than E4's 30–40× from the 5–40 Hz band. That band holds high-frequency content (vibration among it) that averages out
over the 0.1 s between fixes; the residual at τ = 1 s is what accumulates. **The tuning is in-sample**: the same five flights are used to tune
and to evaluate below.

### Outages: tuned against untuned

The E4 outage windows, rerun with the tuned noise over the same 10 fix-noise seeds (`fixes.seed + 100·j`). Each count is
given as **seed 0 / median over seeds / range**. The untuned rows reproduce E4's spread table. Its seed-0 end errors
match the E4 run to 5.9e-11 m (36 of 45 bit for bit; the other 9 are the MH_02 windows). The E5 records were produced in a
different Python environment from E4's (a different numpy build), and ulp-level input differences grow over an outage, as
E4's parity table shows. In the project's environment (numpy 2.5.4, the one E4 used), seed 0 reproduces all 9 MH_02 E4 end
errors bit for bit with the E5 binary, so the C++ changes leave the rule-off filter unchanged. Rule off and rule on agree on everything up to the end of the outage
(the script asserts it), so the drift columns are given once and lock-out twice.

**Tuning removes the overconfidence; it does not reduce the drift.** Pooled over the five sequences, the windows
leaving the per-axis 3σ envelope drop from a median of 23 to 2 of 29 (10 s), 9 to 2 of 10 (30 s) and 6 to 1 of 6
(60 s). The norm envelope (`‖e‖ > 3√tr P_pp`) is left in 2 of the 450 tuned window-runs (untuned: 18–25 of 45 under each seed).
The end error barely moves: medians of 3.1, 43 and 302 m, against 3.3, 48 and 317 m untuned. E4 already traced the
drift to a floor that no noise setting removes. The tuned envelope is now on the cautious side: its 3σ radius at the end
is 1.8–2.4× the median error (untuned: 0.9–1.2×). Lock-out without the rule falls from 24 to 6 of the 45 windows
(sum of the medians) but does not go away. Per sequence the drift changes both ways (MH_02 60 s: 313 → 405 m;
MH_05: 372 → 271 m), within the seed spread E4 measured.

![Outage drift, tuned vs untuned](figures/e5_outage_tuned.png)

<!-- e5:tables:outages:start -->
| noise | outage [s] | windows | end error, median over windows [m] | 3σ radius at end, median [m] | left per-axis 3σ | left ‖e‖ envelope | locked out, rule off | locked out, rule on | error 5 s after the outage, median, rule off → on [m] |
|---|---|---|---|---|---|---|---|---|---|
| untuned | 10 | 29 | 3.3 / 3.3 / 2.9–3.6 | 3.9 / 3.9 / 3.9–3.9 | 22 / 23 / 22–26 | 9 / 11 / 8–13 | 12 / 12 / 10–16 | 0 / 0 / 0–0 | 6.46 → 0.07 |
| untuned | 30 | 10 | 48.1 / 48.4 / 45.5–53.9 | 45.1 / 45.7 / 45.1–45.9 | 8 / 9 / 8–9 | 5 / 6 / 5–8 | 7 / 7 / 6–8 | 0 / 0 / 0–0 | 73.28 → 0.07 |
| untuned | 60 | 6 | 317.8 / 317.3 / 300.8–338.8 | 283.2 / 283.6 / 282.0–286.5 | 5 / 6 / 5–6 | 4 / 4 / 3–6 | 5 / 5 / 4–5 | 0 / 0 / 0–0 | 389.52 → 0.07 |
| tuned | 10 | 29 | 3.1 / 3.1 / 2.5–3.6 | 7.5 / 7.5 / 7.5–7.5 | 2 / 2 / 1–4 | 0 / 0 / 0–0 | 2 / 2 / 0–3 | 0 / 0 / 0–0 | 0.07 → 0.06 |
| tuned | 30 | 10 | 40.1 / 42.8 / 39.3–47.7 | 79.1 / 79.4 / 79.1–79.5 | 3 / 2 / 1–3 | 0 / 0 / 0–1 | 2 / 2 / 1–3 | 0 / 0 / 0–0 | 0.08 → 0.07 |
| tuned | 60 | 6 | 283.9 / 302.2 / 266.7–325.0 | 536.0 / 536.6 / 535.7–538.0 | 1 / 1 / 0–1 | 0 / 0 / 0–0 | 1 / 2 / 1–2 | 0 / 0 / 0–0 | 0.10 → 0.07 |
<!-- e5:tables:outages:end -->

<!-- e5:tables:outages_seq:start -->
| sequence | outage [s] | windows | end error [m], untuned → tuned | left per-axis 3σ, untuned → tuned | left ‖e‖, untuned → tuned | locked out, rule off: untuned → tuned |
|---|---|---|---|---|---|---|
| MH_01_easy | 10 | 8 | 3.3 → 3.2 | 6.0 → 1.0 | 3.0 → 0.0 | 5.0 → 1.0 |
| MH_01_easy | 30 | 3 | 58.3 → 64.9 | 3.0 → 1.0 | 3.0 → 0.0 | 3.0 → 2.0 |
| MH_01_easy | 60 | 2 | 330.8 → 346.9 | 2.0 → 1.0 | 1.0 → 0.0 | 2.0 → 1.0 |
| MH_02_easy | 10 | 6 | 2.7 → 2.3 | 5.0 → 0.0 | 2.0 → 0.0 | 2.0 → 0.0 |
| MH_02_easy | 30 | 2 | 38.2 → 46.8 | 1.0 → 0.0 | 1.0 → 0.0 | 1.0 → 0.0 |
| MH_02_easy | 60 | 1 | 313.4 → 405.1 | 1.0 → 0.0 | 1.0 → 0.0 | 1.0 → 1.0 |
| MH_03_medium | 10 | 6 | 3.2 → 2.9 | 4.0 → 0.0 | 2.5 → 0.0 | 2.0 → 0.0 |
| MH_03_medium | 30 | 2 | 30.8 → 28.8 | 2.0 → 0.0 | 1.0 → 0.0 | 0.0 → 0.0 |
| MH_03_medium | 60 | 1 | 144.2 → 168.7 | 1.0 → 0.0 | 0.0 → 0.0 | 0.0 → 0.0 |
| MH_04_difficult | 10 | 4 | 4.1 → 4.2 | 3.5 → 1.0 | 1.0 → 0.0 | 3.0 → 0.0 |
| MH_04_difficult | 30 | 1 | 44.9 → 45.6 | 1.0 → 0.0 | 0.0 → 0.0 | 1.0 → 0.0 |
| MH_04_difficult | 60 | 1 | 321.3 → 329.2 | 1.0 → 0.0 | 1.0 → 0.0 | 1.0 → 0.0 |
| MH_05_difficult | 10 | 5 | 3.1 → 2.5 | 4.5 → 0.0 | 2.0 → 0.0 | 1.0 → 0.0 |
| MH_05_difficult | 30 | 2 | 63.5 → 42.9 | 2.0 → 0.0 | 1.0 → 0.0 | 2.0 → 0.0 |
| MH_05_difficult | 60 | 1 | 371.6 → 270.6 | 1.0 → 0.0 | 1.0 → 0.0 | 1.0 → 0.0 |
<!-- e5:tables:outages_seq:end -->

### Re-acquisition rule

On the 5th consecutive gate rejection the filter scales its whole covariance by `α = yᵀ(HPHᵀ)⁻¹y / 3` and takes the
fix with the ordinary Joseph update (derivation §5). Because `R_meas ⪰ 0`, the fix then always passes, with NIS ≤ 3.
Scaling all of `P` keeps the position–velocity–attitude correlations built up while dead reckoning, so one fix corrects
velocity and attitude too. Every use is logged: Python `ESKF.reacquisitions` and a WARNING; C++ `reacquisitions()` and
stderr; both per-step logs set `accepted = 2`. The rule is off by default, and C++ matches Python to 2e-13 on two new
parity scenarios that use it (`lockout_reacq`, `reacq_lever_correlated`, `tests/test_cpp_parity.py`).

![Re-acquisition after 60 s outages](figures/e5_reacq.png)

**With the rule on, no window ends locked out**, in either noise setting, under any of the 10 seeds (0 of 45 in
every case). The rule fires at most once per window. Untuned, it fires on the 5th fix after every locked-out outage,
0.4 s after the fixes return. Five seconds after the outage the median error is 0.07 m (worst 0.21 m), against 6.5,
73 and 390 m (10, 30, 60 s windows) without the rule. With tuned noise most windows recover on their own (median
0.07–0.10 m without the rule), and the rule only acts on the few that still lock out.

**It does not change results without an outage.** The 10 no-outage EuRoC runs (E4's accuracy table, untuned and tuned)
are bit-identical with the rule on (last two columns), and so is the E2 Monte Carlo without its dropout (below).

<!-- e5:tables:accuracy:start -->
| noise | sequence | ATE, no alignment [m] | fixes | rejected | longest run of rejections | mean NIS | rule on: log bit-identical | rule on: re-acquisitions |
|---|---|---|---|---|---|---|---|---|
| untuned | MH_01_easy | 0.092 | 1530 | 33 | 2 | 3.54 | yes | 0 |
| untuned | MH_02_easy | 0.084 | 1214 | 18 | 4 | 3.31 | yes | 0 |
| untuned | MH_03_medium | 0.083 | 1209 | 19 | 2 | 3.29 | yes | 0 |
| untuned | MH_04_difficult | 0.086 | 860 | 20 | 2 | 3.40 | yes | 0 |
| untuned | MH_05_difficult | 0.091 | 1095 | 15 | 2 | 3.32 | yes | 0 |
| tuned | MH_01_easy | 0.070 | 1530 | 15 | 1 | 3.03 | yes | 0 |
| tuned | MH_02_easy | 0.066 | 1214 | 6 | 1 | 2.92 | yes | 0 |
| tuned | MH_03_medium | 0.070 | 1209 | 9 | 1 | 2.90 | yes | 0 |
| tuned | MH_04_difficult | 0.066 | 860 | 10 | 1 | 2.91 | yes | 0 |
| tuned | MH_05_difficult | 0.072 | 1095 | 6 | 1 | 2.84 | yes | 0 |
<!-- e5:tables:accuracy:end -->

The untuned ATE is E4's evo number to the last digit. **Tuned noise also helps with fixes**: ATE 0.066–0.072 m
against 0.083–0.092 m, mean NIS 2.84–3.03 instead of 3.29–3.54, and 0.5–1.0% of fixes rejected at the 1% gate instead
of 1.4–2.3%. That is close to what a consistent filter gives, but it is measured on the flights the noise was tuned on.

With the E2 dropout (30 s), the rule changes only the runs where it fires:

<!-- e5:tables:consistency:start -->
| batch (N = 50) | seeds | NEES mean, off → on | NIS mean, off → on | rejected, off → on | runs where the rule fired | max \|ΔNEES\| over the other runs | runs with ≥ 10 s of rejections, off → on |
|---|---|---|---|---|---|---|---|
| 0 | 0–49 | 15.75 → 15.75 | 3.00 → 3.00 | 1.02% → 1.02% | 0  | 0.0e+00 | 0 → 0 |
| 1 | 50–99 | 15.05 → 15.05 | 3.00 → 3.00 | 1.01% → 1.01% | 0  | 0.0e+00 | 0 → 0 |
| 2 | 100–149 | 15.31 → 15.31 | 3.03 → 3.03 | 1.08% → 1.08% | 0  | 0.0e+00 | 0 → 0 |
| 3 | 150–199 | 15.54 → 15.54 | 3.00 → 3.00 | 1.08% → 1.08% | 0  | 0.0e+00 | 0 → 0 |
| 4 | 200–249 | 15.31 → 15.31 | 3.00 → 3.00 | 1.08% → 1.08% | 0  | 0.0e+00 | 0 → 0 |
| 5 | 250–299 | 15.28 → 15.12 | 3.20 → 3.01 | 2.36% → 1.07% | 2 [266, 269] | 0.0e+00 | 2 → 0 |
| 6 | 300–349 | 15.01 → 14.96 | 3.04 → 3.03 | 1.15% → 1.10% | 1 [317] | 0.0e+00 | 0 → 0 |
| 7 | 350–399 | 15.88 → 15.84 | 3.03 → 3.02 | 1.03% → 0.97% | 1 [395] | 0.0e+00 | 0 → 0 |
| 8 | 400–449 | 14.69 → 14.69 | 3.02 → 3.02 | 0.95% → 0.95% | 0  | 0.0e+00 | 0 → 0 |
| 9 | 450–499 | 15.69 → 15.69 | 3.01 → 3.01 | 1.03% → 1.03% | 0  | 0.0e+00 | 0 → 0 |

Without the dropout (batch 0, seeds 0–49): the rule fired in 0 runs and NEES, errors, sigmas, NIS and gate decisions are bit-identical with it on and off (NEES mean 15.42, NIS mean 3.00, 1.05% rejected).
<!-- e5:tables:consistency:end -->

In the E2 Monte Carlo (120 s, one 30 s dropout, 10 batches of 50), the rule fires in 4 of 500 runs (seeds 266, 269,
317 and 395), each after the dropout. The other 496 runs are bit-identical (max |ΔNEES| = 0). The two runs E2 counted as
locked out (≥ 10 s of rejections, batch 5) recover, and that batch's NIS mean goes from 3.20 to 3.01 and its rejections
from 2.36% to 1.07%. Seeds 317 and 395 had a run of 5 rejections after the dropout but fewer than 10 s of rejections in
all, so they recovered without the rule; in 2 of 500 runs it acts where it was not needed. The largest change of a
batch's mean NEES is 0.16 (batch 5, from the two recovered runs). Without the
dropout nothing changes at all (last line).

### Fault injection

20 m position jumps on 2% of fixes (random direction) and dropout bursts (Poisson, one per 40 s on average, 2–20 s
long), none in the first 20 s, all seeded (`configs/e5.yaml`, `python/navekf_py/faults.py`). EuRoC: 5 sequences × 10
seeds per configuration. Simulator: 50 runs of `configs/e2_consistency.yaml` (σ = 1 m fixes, consistent noise) with its
fixed dropout removed. **Detection rate** = delivered jumps not accepted (a jump the rule accepts counts as missed).
**False-rejection rate** = clean fixes rejected; for a consistent filter it should be the 1% of the 99% gate.

<!-- e5:tables:faults:start -->
| data | noise | rule | runs | dropout bursts | jumps delivered | detection rate | jumps accepted by the rule | clean fixes | false-rejection rate | of which ≤ 5 s after a dropout | re-acquisitions on clean fixes | runs ending locked out | position RMSE, median / max [m] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| EuRoC | untuned | off | 50 | 70 | 802 | 99.3% | 0 | 50755 | 24.71% | 1674 | 0 | 20 | 1.22 / 428.80 |
| EuRoC | untuned | on | 50 | 70 | 802 | 99.9% | 1 | 50755 | 2.18% | 176 | 29 | 0 | 0.55 / 3.27 |
| EuRoC | tuned | off | 50 | 70 | 802 | 99.9% | 0 | 50755 | 2.45% | 136 | 0 | 2 | 0.59 / 55.34 |
| EuRoC | tuned | on | 50 | 70 | 802 | 99.9% | 1 | 50755 | 1.09% | 53 | 3 | 0 | 0.59 / 3.66 |
| simulator | consistent | off | 50 | 84 | 786 | 100.0% | 0 | 50341 | 1.05% | 44 | 0 | 0 | 0.90 / 4.22 |
| simulator | consistent | on | 50 | 84 | 786 | 100.0% | 0 | 50341 | 1.05% | 44 | 0 | 0 | 0.90 / 4.22 |
<!-- e5:tables:faults:end -->

- **The gate catches the 20 m jumps**: all 786 on the simulator and 796–801 of 802 on EuRoC. The misses are jumps
  that passed the gate while `P` was large after a dropout (6 untuned and 1 tuned, rule off), and one jump per noise
  setting that the rule accepted because it was the 5th rejection in a row after a dropout.
- **On the consistent simulator the false-rejection rate is the gate's 1% (1.05%), and the rule never fires**, even
  after 20 s dropouts: on a consistent filter it changes nothing.
- **On EuRoC the dropouts are what hurts.** Untuned without the rule, 20 of 50 runs end locked out, 24.7% of clean
  fixes are rejected, and the worst run's RMSE is 429 m. With the rule no run locks out, 2.18% of clean fixes are
  rejected, and the worst RMSE is 3.3 m. Tuned noise alone gets to 2 locked runs and 2.45%. Tuned plus the rule gives
  1.09% false rejections, no lock-out and a worst RMSE of 3.7 m, at the price of 1 accepted jump in 802.
- The rule's known weakness is a fault that lasts: after 5 rejections it accepts whatever the fixes say. Isolated jumps
  at 2% rarely line up that way; a sustained offset (multipath, a wrong map) would be accepted. Only isolated jumps are
  injected here, so that case is not measured.

Regenerate (the release binary from E3; EuRoC data as in E4; no evo needed):

```bash
python -I scripts/run_allan.py --write-results docs/results.md          # ~15 s
python -I scripts/tune_euroc_noise.py --write-results docs/results.md   # < 1 min, checks configs/euroc_tuned.yaml
python -I scripts/run_e5.py --write-results docs/results.md             # all other E5 tables and both outage figures, ~45 min
python -I scripts/run_e5.py --parts accuracy consistency faults         # the quicker parts alone (~8 min)
```
