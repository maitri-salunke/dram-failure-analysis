"""Retention-time model for weak cells, calibrated from the SPICE Monte Carlo where available.

Two populations, as observed on real parts (Liu et al., ISCA 2013; Hamamoto et al., 1998):
the bulk population set by normal access-transistor and junction leakage, which is far above
the refresh interval, and a small tail of leaky cells caused by defects. Only the tail
matters for test and repair, so the die model samples only cells below a cutoff.

The temperature acceleration (how much retention shrinks per 10 C) is fitted to the tail
cells of the SPICE retention Monte Carlo (results/retention_mc_cells.csv, population "tail")
when it exists, otherwise taken from the commonly quoted rule that retention roughly halves
every 10 C. Only the acceleration is taken from SPICE: SKY130 junctions leak far more than a
DRAM process, so absolute SPICE retention times are about 100x short (see docs/DESIGN.md).
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPICE_CSV = ROOT / "results" / "retention_mc_cells.csv"


@dataclass(frozen=True)
class RetentionModel:
    accel_per_10c: float = 2.0
    # Defect tail at 85 C: lognormal in ms. Median and spread are assumptions chosen to put a
    # few tens of cells per bank below a 256 ms test pause; see docs/DESIGN.md.
    tail_median_ms: float = 400.0
    tail_sigma: float = 1.1
    tail_cells_per_bank: float = 60.0
    source: str = "default"

    def sample_tail(self, rng, n: int):
        return [self.tail_median_ms * math.exp(self.tail_sigma * rng.gauss(0.0, 1.0)) for _ in range(n)]

    def fraction_below(self, t_ms: float) -> float:
        z = (math.log(t_ms) - math.log(self.tail_median_ms)) / self.tail_sigma
        return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _median(xs):
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def load(path: Path = SPICE_CSV) -> RetentionModel:
    """Fit the weak-cell temperature acceleration to the SPICE retention Monte Carlo, if present."""
    if not path.exists():
        return RetentionModel()
    by_t: dict[float, list[float]] = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            if row.get("population", "tail") != "tail":
                continue
            t, r = float(row["temp_c"]), float(row["retention_ms"])
            if r > 0 and math.isfinite(r):
                by_t.setdefault(t, []).append(r)
    temps = sorted(by_t)
    if len(temps) < 2:
        return RetentionModel()
    # Least-squares slope of ln(median retention) against temperature.
    xs = temps
    ys = [math.log(_median(by_t[t])) for t in temps]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    accel = math.exp(-10.0 * slope)
    return RetentionModel(accel_per_10c=accel, source=f"SPICE tail cells ({path.name}, {len(temps)} temperatures)")
