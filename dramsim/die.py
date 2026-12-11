"""Random dies: physical defects drawn with clustering, expanded into fault primitives.

Hard defects per bank follow a negative binomial (Poisson with a gamma-distributed defect
density), the same clustering model used for wafer yield. Weak-retention and row-hammer
cells are intrinsic to the array and drawn separately as Poisson counts.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from . import faults as F
from .geometry import Geometry
from .retention import RetentionModel

# Relative frequency of hard-defect root causes (assumed; see docs/DESIGN.md).
HARD_MIX = {
    "single_cell": 0.40,
    "coupling": 0.18,
    "particle": 0.10,
    "wl_open": 0.07,
    "bl_short": 0.07,
    "wl_short": 0.06,
    "sense_amp": 0.07,
    "row_decoder": 0.05,
}


@dataclass(frozen=True)
class DieParams:
    hard_defects_mean: float = 3.0      # per bank
    clustering_alpha: float = 2.0       # negative-binomial alpha (smaller = more clustered)
    hammer_cells_mean: float = 25.0     # susceptible cells per bank
    hammer_median: float = 120_000.0    # activation dose (both neighbours) to flip
    hammer_sigma: float = 0.35
    vrt_fraction: float = 0.15          # weak cells showing variable retention time
    vrt_factor_median: float = 3.0      # retention ratio between the two VRT states
    vrt_factor_sigma: float = 0.5
    retention: RetentionModel = field(default_factory=RetentionModel)


@dataclass
class Die:
    index: int
    defects: list[F.Defect]


def _poisson(rng: random.Random, lam: float) -> int:
    # Knuth for small lambda, normal approximation for large.
    if lam > 50:
        return max(0, round(rng.gauss(lam, lam ** 0.5)))
    L, k, p = pow(2.718281828459045, -lam), 0, 1.0
    while True:
        p *= rng.random()
        if p <= L:
            return k
        k += 1


def _neighbour(geo: Geometry, rng, r, c):
    """A physically adjacent cell in the same subarray: next column or next row."""
    if rng.random() < 0.5 and c + 1 < geo.cols:
        return r, c + 1
    nb = geo.phys_neighbours(r)
    return (rng.choice(nb), c) if nb else (r, (c + 1) % geo.cols)


def _hard_defect(cause: str, geo: Geometry, rng: random.Random) -> F.Defect:
    sa = rng.randrange(geo.subarrays)
    r0 = sa * geo.rows_per_sa
    row = r0 + rng.randrange(geo.rows_per_sa)
    col = rng.randrange(geo.cols)
    prims: list[F.Primitive] = []
    loc: dict = {"subarray": sa}

    if cause == "single_cell":
        if rng.random() < 0.7:
            prims.append(F.StuckAt(((row, col),), rng.randrange(2)))
        else:
            prims.append(F.Transition(((row, col),), rng.random() < 0.5))
        loc.update(row=row, col=col)
    elif cause == "coupling":
        agg = _neighbour(geo, rng, row, col)
        kind = rng.choice(("in", "id", "st"))
        cells = ((row, col), agg)
        if kind == "in":
            prims.append(F.CouplingInversion(cells, rng.random() < 0.5))
        elif kind == "id":
            prims.append(F.CouplingIdempotent(cells, rng.random() < 0.5, rng.randrange(2)))
        else:
            prims.append(F.CouplingState(cells, rng.randrange(2), rng.randrange(2)))
        loc.update(row=row, col=col)
    elif cause == "particle":
        rad = rng.choice((1, 1, 2, 2, 3, 4))
        for dr in range(-rad, rad + 1):
            for dc in range(-rad, rad + 1):
                rr, cc = row + dr, col + dc
                if dr * dr + dc * dc <= rad * rad and r0 <= rr < r0 + geo.rows_per_sa and 0 <= cc < geo.cols:
                    prims.append(F.StuckAt(((rr, cc),), rng.randrange(2)))
        loc.update(row=row, col=col, radius=rad)
    elif cause == "wl_open":
        # Break somewhere along the wordline: cells beyond it are never connected, and the
        # sense amp resolves its precharged bitline to a fixed but cell-specific value.
        brk = rng.randrange(geo.cols)
        prims += [F.StuckAt(((row, c),), rng.randrange(2)) for c in range(brk, geo.cols)]
        loc.update(row=row, col_from=brk)
    elif cause == "wl_short":
        nb = geo.phys_neighbours(row)
        other = max(nb) if row + 1 in nb else min(nb)
        prims += [F.Bridge(((row, c), (other, c))) for c in range(geo.cols)]
        loc.update(rows=sorted((row, other)))
    elif cause == "bl_short":
        c = min(col, geo.cols - 2)
        prims += [F.Bridge(((r, c), (r, c + 1))) for r in range(r0, r0 + geo.rows_per_sa)]
        loc.update(cols=[c, c + 1])
    elif cause == "sense_amp":
        # Stripe s sits between subarrays s and s+1; a dead latch always resolves the same
        # way, which reads as opposite logical values on the true and the anti side.
        stripe = rng.randrange(geo.subarrays - 1)
        raw = rng.randrange(2)
        for s in geo.sa_stripe_pair(stripe):
            base = s * geo.rows_per_sa
            for r in range(base, base + geo.rows_per_sa):
                prims.append(F.StuckAt(((r, col),), raw ^ geo.anti(r)))
        loc = {"subarray": stripe, "stripe": stripe, "col": col}
    elif cause == "row_decoder":
        # A stuck address bit: logical row x selects the wordline of the row that differs
        # from it in bit b, for every column.
        b = rng.randrange(1, 9)
        lx = geo.log_row(row)
        ly = lx ^ (1 << b)
        px, py = geo.phys_row(lx), geo.phys_row(ly)
        prims += [F.AddressAlias(((px, c), (py, c))) for c in range(geo.cols)]
        loc.update(rows=[px, py], bit=b)
    else:
        raise ValueError(cause)
    return F.Defect(cause, prims, loc)


def make_die(index: int, geo: Geometry, p: DieParams, seed: int = 0) -> Die:
    rng = random.Random(seed * 1_000_003 + index)
    defects: list[F.Defect] = []
    density = rng.gammavariate(p.clustering_alpha, p.hard_defects_mean / p.clustering_alpha)
    causes, weights = zip(*HARD_MIX.items())
    for _ in range(_poisson(rng, density)):
        defects.append(_hard_defect(rng.choices(causes, weights)[0], geo, rng))

    for t in p.retention.sample_tail(rng, _poisson(rng, p.retention.tail_cells_per_bank)):
        r, c = rng.randrange(geo.rows), rng.randrange(geo.cols)
        factor = 1.0
        if rng.random() < p.vrt_fraction and rng.random() < 0.5:
            # Caught in its normal state during this test session.
            factor = max(1.2, p.vrt_factor_median * pow(2.718281828459045, p.vrt_factor_sigma * rng.gauss(0, 1)))
        prim = F.WeakRetention(((r, c),), t, p.retention.accel_per_10c, factor)
        defects.append(F.Defect("weak_retention", [prim], {"subarray": geo.subarray(r), "row": r, "col": c}))

    for _ in range(_poisson(rng, p.hammer_cells_mean)):
        r, c = rng.randrange(geo.rows), rng.randrange(geo.cols)
        thr = int(p.hammer_median * pow(2.718281828459045, p.hammer_sigma * rng.gauss(0, 1)))
        defects.append(F.Defect("row_hammer", [F.HammerVictim(((r, c),), thr)],
                                {"subarray": geo.subarray(r), "row": r, "col": c}))
    return Die(index, defects)
