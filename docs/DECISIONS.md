# Decisions

One line per choice that the spec left open, newest checkpoint last. Format:
**choice**: why. (Where it lives.)

## E2: Python ESKF

- **Batch axis everywhere** (`P` is `(..., 15, 15)`): the 50-run Monte Carlo is one batched filter (~6 s for 50 × 120 s at 200 Hz). The single-run path is the same code; `test_batched_filter_equals_single_runs` pins them to round-off. (`eskf.py`)
- **Step order: updates at `t_k`, then the hook/log, then propagate with sample `k`**: one fixed sequence for E3 to copy, written at the top of `eskf.py`.
- **`F, G` from the start-of-step nominal state**, computed *before* `propagate.propagate` advances it: matches the zero-order hold in conventions §6 and derivation §4.
- **The filter calls `propagate.propagate` for the nominal step**; it never re-implements §6.
- **`G Q_c Gᵀ` built each step from `G`**, though with isotropic noise it is constant (`R σ² I Rᵀ = σ² I`): it stays correct for anisotropic noise later, at negligible cost.
- **`"second"` discretization = `Φ₂` plus the `Q_d` you get by integrating `Φ(τ) Q Φ(τ)ᵀ` with `Φ(τ) ≈ I + Fτ`** (`Q dt + ½(FQ + QFᵀ)dt² + ⅓FQFᵀdt³`). The derivation names a second-order `Φ` but no `Q_d` to go with it. The error is still `O(dt³)` against Van Loan (tested).
- **Van Loan via `scipy.linalg.expm` on the stacked 30×30 matrices**: exact reference, tested against `expm(F dt)` and Simpson quadrature.
- **Fixes must land on IMU timestamps; `run` raises otherwise**: true for the simulator (200 Hz / 10 Hz). Splitting a step at the fix time is left to E4 (datasets).
- **Gate = `chi2.ppf(0.99, 3)` = 11.3449** (derivation rounds it to 11.345); `gate=None` disables it. NIS is computed and logged for every fix, rejected or not, and the NIS statistics include rejected fixes (that is the χ²(3) population).
- **A rejected fix leaves `x̂` and `P` bit-identical** (masked with `np.where`, not "update with K = 0"). Each rejection is appended to `ESKF.rejections` (t, run, NIS) and logged at INFO level.
- **`K = solve(S, H P)ᵀ` and `NIS = yᵀ solve(S, y)`**, `S` symmetrized first; Joseph form; `P` symmetrized after every propagate, update and reset.
- **`inject_and_reset` runs right after each accepted update** (`update_position(..., inject=True)` by default); `inject=False` is for tests that look at `δx̂`.
- **Identity reset skips the `G_r P G_rᵀ` product** rather than multiplying by `I`, so `"identity"` is bit-exact "no reset".
- **`so3.right_jacobian` now broadcasts** (needed by the batched reset); the single-vector path and its branch are unchanged.
- **Min-eigenvalue check is opt-in** (`check_psd`, `psd_tol`); it raises `FloatingPointError`. Off in the Monte Carlo, on in the exactness test.
- **Per-step log = Python lists, turned into arrays on demand** (`StepLog.arrays()`): one row per IMU step (posterior after propagation, `nis = nan`) and one per update (after reset). Off in the Monte Carlo (`log=False`).
- **Init from truth draws the initial error exactly from `P₀`**: `x̂₀ = truth ⊞ (−δx₀)`, `δx₀ ~ N(0, P₀)`, from `SeedSequence(seed + i, spawn_key=(2,))` (independent of the simulator's IMU and GPS streams, children 0 and 1). The true biases start at 0 and the *estimate* is perturbed; for the error statistics this is the same as random true biases.
- **Honest `P₀` (σ)**: p 2 m, v 0.2 m/s, roll/pitch 0.02 rad, yaw 0.05 rad, b_a 0.05 m/s², b_g 2e-3 rad/s. "Overconfident" = the filter starts with `P₀/100` (σ/10) while the error is still drawn from the honest `P₀`. (`consistency.P0_DEFAULT`)
- **Static init returns the state; `static_init_P0` gives a matching `P₀` with the tilt / accel-bias correlation** `δθ ≈ (1/g)[û]× δb_a`. Without that term, an accel bias looks like a tilt the filter is sure about. `b_a = 0`, `v = 0`, yaw given, no Earth rate.
- **NEES on the GPS-period grid (10 Hz), on the posterior** (after any update at that time), including ticks inside the dropout. Truth position on the consistent stream is `p_ref` (the §6 recursion), not the analytic `p` (they differ by 3.7e-6 m).
- **Headline MC on the consistent stream**: there the filter's process model is exact, so any NEES excess is the filter's fault. The analytic stream is reported as an ablation (the integrator error is then unmodeled).
- **E2 run = 120 s with a 30 s dropout at [60, 90) s** (`configs/e2_consistency.yaml`); `configs/sim.yaml` (60 s, 10 s dropout) drives the fast smoke test.
- **"In band" is the share of time in band, averaged over independent batches, with the gate off.** The band is per time step, so a consistent filter is inside 95% of the time in expectation, whatever the correlation over time; correlation only widens the spread between batches. The slow test uses 6 batches × 50 runs on seeds used nowhere else and requires ≥ 91% (NEES, 3 standard errors below 95%, from a batch std of about 3 points) and ≥ 93% (NIS). This replaced a single-batch ≥ 70% threshold that had been set after seeing seed 0 read 76%. Measured: 96.5% ± 0.9% over 12 batches (results.md). The gate is left off because it deliberately truncates the innovations; its cost is reported separately.
- **Default `pytest` deselects `slow`** (`addopts = "-m 'not slow'"`); run the 50-run test with `pytest -m slow`.

## E3: C++ port

- **`Quat` is an `Eigen::Vector4d` holding `[w, x, y, z]`, not `Eigen::Quaterniond`**: the storage order in conventions §3 then holds in C++ too; `so3::to_eigen` / `from_eigen` are the only crossings, pinned by `test_eigen_quaternion_order`. (`types.hpp`, `so3.hpp`)
- **Formulas written out in Python's order of operations, with `-ffp-contract=off` on every target**: `§6`, `quat_mul`, `Exp`, `Log` and `J_r` match term by term. Matrix products use Eigen and BLAS on each side, so those agree to round-off only. (`so3.hpp`, `eskf.cpp`, `CMakeLists.txt`)
- **`S` is solved with `PartialPivLU`**: the same algorithm as `np.linalg.solve`. (`eskf.cpp`)
- **A rejected fix returns before `K` and the Joseph update are computed**: Python computes them and masks them out; the state and `P` are bit-identical either way, and it is what makes a rejected update 8× cheaper. (`eskf.cpp`)
- **A rejection counter instead of Python's list of `Rejection`s**: a growing list would allocate in the filter loop; the log row carries `t_ns`, NIS and `accepted`. (`eskf.hpp`)
- **The gate is the literal `11.344866730144373`, as specified**: scipy 1.18.1's `chi2.ppf(0.99, 3)` returns 11.34486673014437, 2 ulp (3.6e-15) lower, and this can vary by scipy version. The parity runs hand Python's value to C++ through the config, so they compare the filters and not that digit. (`eskf.hpp`, `parity.py`)
- **`--parity` logs `q` raw and the upper triangle of `P`; the default log and the TUM file log `w ≥ 0` and `diag P`**: conventions §3 asks for `w ≥ 0` when logging, while Python's `StepLog` logs `q` raw. Comparing raw values also avoids false sign flips near `w ≈ 0`. (`apps/run_dataset.cpp`)
- **`run()` takes two callbacks**: `hook(k, filter)` is Python's hook (posterior at `t_k`, drives the TUM file) and `on_row` replaces `StepLog` (one call per IMU step or update). `run` requires sorted fixes and throws otherwise; the CLI sorts them with a stable sort, like Python's `sorted`. (`eskf.hpp`)
- **The no-heap proof uses two detectors, each with a positive control**: Eigen's `EIGEN_RUNTIME_NO_MALLOC` with assertions forced on (Eigen allocates with `malloc`, which `operator new` would not see), and a replaced global `operator new`. It covers all 3 discretizations, both resets, `check_psd`, and accepted and rejected fixes. (`tests/cpp/test_no_alloc.cpp`)
- **Config numbers go through `strtod`, not yaml-cpp's stream extraction**: correctly rounded on every platform, and the stream version refuses subnormals. Unknown keys in `filter`, `initial` and `imu_noise` are errors. (`config.cpp`)
- **Eigen is fetched header-only** (`SOURCE_SUBDIR` pointing nowhere) so its CMake project is never added; **yaml-cpp 0.8.0 builds with `CMAKE_POLICY_VERSION_MINIMUM=3.5`** because CMake 4 refuses its `VERSION 3.4` otherwise. (`CMakeLists.txt`)
- **C++ tests draw from a hand-written SplitMix64 with Box-Muller**: `std::` distributions differ between libc++ and libstdc++. (`tests/cpp/test_util.hpp`)
- **Golden files are generated in pytest's temp directory, never stored**: about 90 MB of text for the 10 scenarios. (`tests/test_cpp_parity.py`)
- **TSan is not run**: the filter, the CLI and the tests start no threads. (`.github/workflows/core.yml`)
- **`J_r`'s behaviour just above the small-angle threshold is ported unchanged**: for `θ` slightly over 1e-8, `1 − cos θ` is exactly 0 in `double`, so the regular branch drops the `−½[φ]×` term, a jump of about `½θ` (≈ 5e-9). Same in both languages and harmless at this size. (`so3.hpp`)

## E4: EuRoC machine hall

- **Filter body frame = the IMU frame; world = EuRoC's frame directly**: `T_BS` is the identity in both yaml files, the gyro matches the ground-truth rate within 0.01°, and the frame is gravity-aligned to 0.004°. The loader applies a rotation-only `T_BS` and raises on translation, which would need angular-rate terms. (`euroc.py`)
- **Static init = ground-truth attitude plus the smallest rotation putting measured gravity on +z**: this IMU has x up, so ZYX roll/pitch from `eskf.static_init` is near gimbal lock. (`euroc.static_init_tilt_corrected`)
- **Filter starts at the end of the first still segment**, not at the start of the data: four of five sequences do not begin still. Thresholds (0.1 m/s², 0.01 rad/s, 1 s) are about 3.5× and 4× the white noise and were fixed before the first filter run; they are a judgement call. (`configs/euroc.yaml`)
- **Fixes: 10 Hz on every 20th IMU sample, σ = 0.10 m per axis, ground truth interpolated at IMU timestamps**: about 1% of the room extent, the order of a good indoor beacon system. A 1 m sigma would be too large for an 8-19 m room. Fixes on IMU times avoid the split-step that E3 flagged as a possible need; ground truth is within 256 ns of IMU samples. (`euroc.synthesize_fixes`)
- **Seeded by `SeedSequence(seed + i, spawn_key=...)`**: fix noise and the initial position are independent streams. (`euroc.py`, conventions §8)
- **Gyro bias `P₀` widened to `σ = 2e-3` rad/s**: the averaging-noise term is about 1e-4, smaller than the measured 1.4e-3 gap between still means and the ground-truth batch biases. Decided from the data before the first filter run. (`euroc.build_P0`)
- **`P₀` yaw `σ = 0.02` rad is a guess**: ground-truth attitude accuracy is unpublished. (`configs/euroc.yaml`)
- **Outage windows by rule (20 s warm-up, 5 s between and after), one run per window**, so every window starts from a filter that has seen the same earlier fixes. (`euroc.outage_windows`)
- **Envelope checks defined up front**: norm (`‖e‖ > 3√tr P_pp`, the line on the plot) and per-axis (`|e_i| > 3σ_i`), both reported.
- **Gate left on (99%) in every run**: it is how the filter runs. The post-outage lock-out it produces is reported, and fixing it (a re-acquisition rule) is left for the robustness checkpoint, because a fix here would change what the outage drift means.
- **C++ runs the sweep, Python runs the agreement check**: about 40 s instead of minutes on a fanless machine. Same CSV inputs and config for both; `run_dataset` needed no changes. (`scripts/run_euroc.py`)
- **evo through its Python API, optional extra `eval`, imported only by `evo_metrics`**: the core CI path does not install it, and its one test skips without it. RPE uses 200 frames (1 s at 200 Hz) because evo has no seconds unit for RPE. (`euroc_eval.py`)
- **Parity tolerance read as absolute and relative**: after a long outage `P` has entries of order 1e4 m² and `|ΔP|` reaches 2e-8, so the table gives both `max|ΔP|` and `max|ΔP| / max|P|`. The CI parity test on the fixture stays at 1e-9.
- **Diagnostics are a separate script, and the ×30 noise run is opt-in** (`--scale-imu-white`, refuses `--write-results`): it is not tuned baseline and must not become one by accident. (`scripts/diagnose_euroc.py`, `scripts/run_euroc.py`)
- **Outage results are also reported over 10 fix-noise seeds** (`fixes.seed + 100·j`, opt-in `--seed-spread`, count fixed before running): a single draw moved one sequence's 60 s drift by tens of percent. Seed 0 stays the reported baseline and must reproduce exactly; the spread covers fix noise only, not other flights. (`scripts/run_euroc.py`, `euroc_eval.seed_spread`)

## E5: noise tuning, re-acquisition, fault injection

- **Allan deviation is the overlapping estimator from the cumulative sum, with fixed-slope fits read at τ = 1 s (N) and τ = 3 s (K)** over the longest run of points whose local log-log slope is within 0.1 of ∓½. It is validated on 4 h of simulated still IMU with known densities; a model fit of `N²/τ + K²τ/3` was not needed. (`allan.py`, `scripts/run_allan.py`)
- **No Allan result is claimed on EuRoC**: only MH_05 begins still, and its still segment is 3 s, far too short for the τ⁺½ branch (which needs τ of tens to hundreds of seconds, so hours of data). No other dataset was downloaded. (`docs/results.md`)
- **Tuned white noise = max(datasheet, median over sequences of the axis-RMS ground-truth-residual Allan deviation at τ = 1 s)**, rounded to 2 digits: σ_a = 0.03 (15×), σ_g = 5.9e-4 (3.5×). τ = 1 s is the time scale on which the filter integrates between fixes, and the residual is close to white from 0.1 to 10 s. The rule was fixed before any tuned run. (`scripts/tune_euroc_noise.py`)
- **The tuning is in-sample**: residuals come from the same five flights that are then evaluated. The five per-sequence values agree to within 1.6× (accel) and 1.5× (gyro), so leave-one-out was not worth the complexity; it is stated as a limit, not hidden.
- **Ground truth is matched to the nearest IMU sample** for the residuals: a one-sample mismatch (an early `searchsorted` draft) inflated the gyro residual about 2× through the rate derivative.
- **Gyro residual is a lower bound**: ground-truth attitude is estimated from these gyros, so part of the gyro error is absorbed into the reference. The datasheet rate-noise density is the floor.
- **Bias random walks kept from sensor.yaml**: the datasheet gives bias stability, not a random walk, and the ground-truth bias tracks imply 25–100× less, which would make the filter even more confident about its biases.
- **Datasheet values (ADIS16448 Rev. H typical)**: gyro 0.0135 °/s/√Hz, ARW 0.66 °/√h, bias stability 14.5 °/h; accel 0.23 mg/√Hz, bias stability 0.25 mg. The gyro figures were checked against a datasheet listing; the accelerometer noise density was not re-checked against the PDF. It only acts as a floor, which the residual exceeds 13×.
- **`configs/euroc_tuned.yaml` is a copy of `euroc.yaml` except `imu_noise` and `noise_source: tuned`**; `run_e5.py` checks this, and only that key lets `run_euroc.py` skip the sensor.yaml check. `P₀` still uses the sensor.yaml densities (it models averaging noise while still, where the bench values apply).
- **Re-acquisition = scale all of `P` by `α = yᵀ(HPHᵀ)⁻¹y / 3` on the 5th consecutive rejection, then the ordinary update**: closed form, guaranteed to pass for any lever arm, keeps the p–v–θ–b correlations that let one fix correct velocity and attitude too. Rejected alternatives: resetting `P_pp` only (velocity stays overconfident and the rule fires again and again), and inflating `R` (the update barely moves the state). (`eskf.py`, `eskf.cpp`, `derivation.md` §5)
- **N = 5 fixes (0.5 s at 10 Hz)**: the longest run of rejections in the no-outage EuRoC runs is 4 untuned and 1 tuned, and for a consistent filter five in a row at the 1% gate is a 1e-10 event. Set before the outage runs. (`configs/e5.yaml`)
- **The rule is off by default in both languages** (`reacq_after: null`), so every E2–E4 result and parity scenario is unchanged; when it is on and never fires, the code path is the old one and logs are bit-identical (checked on the E2 Monte Carlo without dropout and on the 10 no-outage EuRoC runs).
- **Every use is logged**: Python keeps a `Reacquisition` record (time, run, NIS, α, rejections before) and logs a WARNING; C++ counts `reacquisitions()`, returns `reacquired`/`alpha` in `UpdateResult`, and `run_dataset` prints each use on stderr; both logs mark the row `accepted = 2`, so the CSV layout is unchanged and old readers (`accepted > 0.5`) count it as accepted.
- **The logged NIS of a re-acquired fix is the one that failed the gate**; `UpdateResult.S` is the covariance after scaling.
- **Faults: isolated 20 m jumps (2% of fixes) and Poisson dropout bursts (one per 40 s, 2–20 s)**, none in the first 20 s, all seeded on their own stream (`spawn_key = 3`). A jump inside a burst is dropped with it; detection is counted on delivered jumps, and a jump the rule accepts counts as missed. (`faults.py`, `configs/e5.yaml`)
- **Simulator faults use `e2_consistency.yaml` with its fixed dropout removed** and the E2 initial-error draw, filtered in C++; per-run dropouts cannot share a batched Python schedule.
- **The rule-on and rule-off outage runs are checked to agree on everything up to the end of the outage** (`table_outages` asserts it), so end error and envelope exits are reported once and lock-out twice.
- **evo is not used in E5**: it is not installed here and installing needs approval. The unaligned ATE is computed directly and reproduces E4's evo numbers to the digit.
