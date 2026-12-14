# nav-ekf

An error-state extended Kalman filter (ESKF) that fuses a 6-axis IMU with
position fixes. It is prototyped in Python as a reference oracle, ported to
C++20/Eigen, and evaluated on simulation, EuRoC and KITTI.

- [`docs/conventions.md`](docs/conventions.md): frames (ENU/FLU), Hamilton `[w,x,y,z]`
  quaternions, local errors, the one integrator, the simulator contract.
- [`docs/derivation.md`](docs/derivation.md): error dynamics, Jacobians, discretization,
  update, reset, drift laws, consistency bands. Checked by `scripts/check_derivation.py`.
- [`docs/results.md`](docs/results.md): numbers and figures per checkpoint.

## Status

| | Checkpoint | Status |
|---|---|---|
| E0 | Conventions and derivation, numerically checked | done |
| E1 | Python simulator (figure-8, IMU + GPS) and IMU dead reckoning; drift laws reproduced | done |
| E2 | Python ESKF with GPS updates; NEES/NIS consistency (50 runs, 30 s dropout) | done |
| E3 | C++20/Eigen port, matching Python to 1e-9 | done |
| E4 | EuRoC machine hall: loader, static init, synthesized fixes, outages, evo ATE/RPE (5 sequences) | done |
| E5 | Noise tuning (datasheet + Allan variance), post-outage re-acquisition rule, fault injection | done |
| E6 | KITTI | – |
| E7 | VoroNav tie-in (`v1.0.0`) | – |
| E8 | Stereo VO | – |

## Layout

```
python/navekf_py/   so3.py, types.py, sim.py, propagate.py, drift.py, frames.py, io.py, eskf.py, consistency.py, parity.py,
                    euroc.py, euroc_eval.py, euroc_fixture.py, allan.py, faults.py
configs/sim.yaml    simulator config (trajectory, IMU noise densities, GPS)
configs/e2_consistency.yaml   E2 Monte Carlo: 120 s with a 30 s GPS dropout
configs/euroc.yaml  E4: fix rate and sigma, outage windows, static init, untuned IMU noise
configs/euroc_tuned.yaml   E5: the same with tuned IMU noise (scripts/tune_euroc_noise.py)
configs/e5.yaml     E5: re-acquisition rule and fault-injection settings
include/navekf/     C++ filter: types, so3, imu_model, eskf, config
src/, apps/         the C++ library and the run_dataset CLI
bench/              Google Benchmark: µs per propagate and update
tests/              pytest suite; tests/cpp/ is the GoogleTest suite
scripts/            check_derivation.py, plot_drift.py, run_consistency.py, export_parity.py,
                    extract_euroc.py, run_euroc.py, diagnose_euroc.py, run_allan.py, tune_euroc_noise.py, run_e5.py
docs/DECISIONS.md   one line per design choice
```

## Running

Python ≥ 3.11 with numpy, scipy, matplotlib and pyyaml:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest                          # the default suite, ~5 s (slow Monte Carlo deselected)
pytest -m slow                  # the 50-run NEES/NIS test, ~8 s
ruff check .
python scripts/check_derivation.py
python scripts/plot_drift.py    # docs/figures/e1_drift.png
python scripts/run_consistency.py   # docs/figures/e2_*.png + E2 tables, ~4 min
python scripts/check_nees_coverage.py   # NEES/NIS time in band over 12 batches, ~3 min
```

`pytest` finds the package through `pythonpath = ["python"]` in `pyproject.toml`,
so an existing environment with those packages also works without installing.
Plain `pytest` deselects tests marked `slow` (`addopts` in `pyproject.toml`); `pytest -m slow`
runs them. CI runs the default suite.

The C++ port needs CMake ≥ 3.25, Ninja and a C++20 compiler. Configuring downloads Eigen 3.4.0,
yaml-cpp 0.8.0, GoogleTest 1.17.0 and Google Benchmark 1.9.4 into the build directory:

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build build
ctest --test-dir build
pytest tests/test_cpp_parity.py   # C++ vs Python at every step, within 1e-9
build/run_dataset --imu imu.csv --gps gps.csv --config cfg.yaml --tum out.tum --log out.csv
```

E4 needs the EuRoC machine-hall data ([`docs/data.md`](docs/data.md), not in this repo), a release build of `run_dataset`, and evo
(`pip install -e ".[eval]"`):

```bash
python -I scripts/run_euroc.py --seed-spread --write-results docs/results.md   # all tables and the outage figure, a few minutes
```

E5 (same data and binary; `run_e5.py` needs no evo):

```bash
python -I scripts/run_allan.py --write-results docs/results.md          # Allan deviation on the simulator, ~15 s
python -I scripts/tune_euroc_noise.py --write-results docs/results.md   # tuned noise from datasheet + ground-truth residuals
python -I scripts/run_e5.py --write-results docs/results.md             # outages tuned vs untuned, rule, faults, MC; ~45 min
```

The re-acquisition rule is off unless `filter.reacq_after` is set (Python `EskfConfig.reacq_after`).

`include/navekf/config.hpp` documents the YAML format, and `apps/run_dataset.cpp` the CSV columns.
