"""Test-flow economics: yield, escapes (DPPM) and tester time for any subset of tests.

Every die is simulated once against the whole catalogue; a flow is then just a subset of
test indices. For a flow, a die is repaired from the cells that flow finds; it ships if the
repair fits. It escapes if it ships with a defect that would fail in the field and whose
cells the repair did not happen to replace.

Field conditions (assumptions, see docs/DESIGN.md): 85 C with the standard 64 ms refresh
window, and an effective row-hammer dose of 40k activations per refresh window after the
controller's and the DRAM's own mitigation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from multiprocessing import Pool

from .algorithms import Test
from .bitmap import run_die
from .die import DieParams, make_die
from .faults import HammerVictim, WeakRetention
from .geometry import Geometry
from .repair import Spares, covered, repair_die

FIELD_REFRESH_MS = 64.0
FIELD_TEMP_C = 85.0
FIELD_HAMMER_DOSE = 40_000

Cell = tuple[int, int]


@dataclass
class CompactDie:
    """What flow evaluation needs from one simulated die."""

    causes: list[str]
    manifests: list[bool]
    required: list[set[Cell]]             # cells to replace to make each defect harmless
    found: list[dict[int, set[Cell]]]      # per defect: test index -> failing cells


def manifests_in_field(defect) -> bool:
    p = defect.primitives[0]
    if isinstance(p, WeakRetention):
        return p.retention_ms(FIELD_TEMP_C) < FIELD_REFRESH_MS
    if isinstance(p, HammerVictim):
        return p.threshold < FIELD_HAMMER_DOSE
    return True


def _simulate_one(args) -> CompactDie:
    i, geo, tests, params, seed = args
    die = make_die(i, geo, params, seed)
    res = run_die(die, tests, geo, seed)
    req = []
    for d, df in zip(die.defects, res.defect_fails):
        cells = set().union(*df.values()) if df else set()
        if isinstance(d.primitives[0], (WeakRetention, HammerVictim)):
            cells = {d.primitives[0].cells[0]}
        req.append(cells)
    return CompactDie([d.cause for d in die.defects], [manifests_in_field(d) for d in die.defects],
                      req, res.defect_fails)


def simulate_lot(n: int, geo: Geometry, tests: list[Test], params: DieParams = DieParams(),
                 seed: int = 1, processes: int | None = None) -> list[CompactDie]:
    jobs = [(i, geo, tests, params, seed) for i in range(n)]
    with Pool(processes) as pool:
        return pool.map(_simulate_one, jobs, chunksize=32)


@dataclass
class FlowResult:
    tests: tuple[int, ...]
    time_ms: float
    tested: int
    shipped: int
    escapes: int

    @property
    def yield_pct(self) -> float:
        return 100.0 * self.shipped / self.tested

    @property
    def dppm(self) -> float:
        return 1e6 * self.escapes / max(self.shipped, 1)

    @property
    def dppm_upper95(self) -> float:
        """One-sided 95% upper bound (exact Poisson); useful when escapes are few or zero."""
        k = self.escapes
        lam = _poisson_upper(k, 0.95)
        return 1e6 * lam / max(self.shipped, 1)


def _poisson_cdf(k: int, lam: float) -> float:
    term = total = math.exp(-lam)
    for j in range(1, k + 1):
        term *= lam / j
        total += term
    return total


def _poisson_upper(k: int, conf: float) -> float:
    """Smallest lambda with P(X <= k) <= 1 - conf (bisection; normal approximation for large k)."""
    if k > 100:
        return k + 1.645 * math.sqrt(k + 1) + 1
    lo, hi = 0.0, k + 10.0 * math.sqrt(k + 1) + 10
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if _poisson_cdf(k, mid) > 1 - conf else (lo, mid)
    return hi


# Repair results per die and fail set: flows that differ only in tests that find nothing new
# on a die reuse its repair. Keyed by id() of the lot's CompactDie objects.
_REPAIR_MEMO: dict[int, dict] = {}


def evaluate(lot: list[CompactDie], flow: tuple[int, ...], tests: list[Test], geo: Geometry,
             spares: Spares = Spares(), method: str = "exact") -> FlowResult:
    flow = tuple(sorted(flow))
    t_ms = sum(tests[i].time_ms(geo) for i in flow)
    shipped = escapes = 0
    for d in lot:
        fails: set[Cell] = set()
        for df in d.found:
            for ti in flow:
                fails |= df.get(ti, set())
        key = (frozenset(fails), spares, method)
        memo = _REPAIR_MEMO.setdefault(id(d), {})
        if key not in memo:
            memo[key] = repair_die(fails, geo, spares, method)
        ok, rows, cols = memo[key]
        if not ok:
            continue
        shipped += 1
        if any(m and not all(covered(c, geo, rows, cols) for c in req)
               for m, req in zip(d.manifests, d.required)):
            escapes += 1
    return FlowResult(flow, t_ms, len(lot), shipped, escapes)


def greedy_flow(lot, tests, geo, spares=Spares(), start=(), max_steps=8):
    """Add, one at a time, the test that removes the most escapes per second of test time."""
    cur = tuple(start)
    path = [evaluate(lot, cur, tests, geo, spares)]
    for _ in range(max_steps):
        best = None
        for i in range(len(tests)):
            if i in cur:
                continue
            r = evaluate(lot, cur + (i,), tests, geo, spares)
            gain = path[-1].escapes - r.escapes
            if gain <= 0:
                continue
            score = gain / max(tests[i].time_ms(geo), 1e-3)
            if best is None or score > best[0]:
                best = (score, r, i)
        if best is None:
            break
        cur = cur + (best[2],)
        path.append(best[1])
    return path
