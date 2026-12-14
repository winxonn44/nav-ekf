"""E5 fault injection on a list of position fixes: position jumps and dropout bursts, seeded.

* **Jump:** each scheduled fix at or after ``t0 + warmup`` is, independently with probability ``jump_prob``, moved by
  ``jump_m`` in a uniformly random direction.
* **Dropout burst:** burst starts form a Poisson process of rate ``dropout_rate_hz`` from ``t0 + warmup``; each lasts
  ``U(dropout_s)`` and removes every fix in ``[start, start + length)``, jumps included. A burst must end at least
  ``tail_s`` before the last fix; later ones are not drawn.

Draw order (fixed): burst gaps and lengths, then one uniform per fix for the jump decision, then one direction per fix.
The caller seeds ``rng`` (scripts/run_e5.py: ``SeedSequence(seed, spawn_key=(3,))``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .types import PositionFix

NS_PER_S = 1_000_000_000


@dataclass
class FaultConfig:
    jump_m: float = 20.0
    jump_prob: float = 0.02
    dropout_rate_hz: float = 0.025
    dropout_s: tuple[float, float] = (2.0, 20.0)
    warmup_s: float = 20.0
    tail_s: float = 5.0


@dataclass
class Faulted:
    fixes: list[PositionFix]  # the delivered fixes, in time order
    is_jump: np.ndarray  # (len(fixes),) bool, per delivered fix
    dropouts: list[tuple[int, int]]  # [start, end) in ns
    n_scheduled: int
    n_dropped: int


def inject(fixes: list[PositionFix], cfg: FaultConfig, rng: np.random.Generator) -> Faulted:
    t = np.array([int(f.t_ns) for f in fixes], dtype=np.int64)
    if len(t) == 0:
        return Faulted([], np.zeros(0, bool), [], 0, 0)
    t_first = int(t[0]) + int(round(cfg.warmup_s * NS_PER_S))
    t_last = int(t[-1]) - int(round(cfg.tail_s * NS_PER_S))

    dropouts: list[tuple[int, int]] = []
    if cfg.dropout_rate_hz > 0:
        start = float(t_first)
        while True:
            start += rng.exponential(1.0 / cfg.dropout_rate_hz) * NS_PER_S
            length = rng.uniform(*cfg.dropout_s) * NS_PER_S
            if start + length > t_last:
                break
            dropouts.append((int(round(start)), int(round(start + length))))
            start += length

    u = rng.uniform(size=len(t))
    d = rng.standard_normal((len(t), 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    jump = (u < cfg.jump_prob) & (t >= t_first)

    dropped = np.zeros(len(t), bool)
    for a, b in dropouts:
        dropped |= (t >= a) & (t < b)

    out, labels = [], []
    for k, f in enumerate(fixes):
        if dropped[k]:
            continue
        p = f.p_W + cfg.jump_m * d[k] if jump[k] else f.p_W
        out.append(PositionFix(f.t_ns, np.asarray(p, dtype=float), f.sigma))
        labels.append(bool(jump[k]))
    return Faulted(out, np.array(labels, bool), dropouts, len(t), int(dropped.sum()))


def gate_table_row(flags: np.ndarray, is_jump: np.ndarray) -> dict:
    """Gate outcome against the injected labels. ``flags``: per delivered fix, 0 rejected, 1 accepted, 2 re-acquired.

    * detection rate: jumps not accepted (a jump the rule re-acquires counts as missed);
    * false-rejection rate: clean fixes rejected.
    """
    flags = np.asarray(flags)
    if flags.shape != is_jump.shape:
        raise ValueError("one flag per delivered fix")
    jumps, clean = is_jump, ~is_jump
    return {
        "jumps": int(jumps.sum()),
        "jumps_rejected": int(np.sum(jumps & (flags == 0))),
        "jumps_reacquired": int(np.sum(jumps & (flags == 2))),
        "clean": int(clean.sum()),
        "clean_rejected": int(np.sum(clean & (flags == 0))),
        "clean_reacquired": int(np.sum(clean & (flags == 2))),
    }
