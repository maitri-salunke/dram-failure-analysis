"""Fault simulation: run a test against one primitive and report which addresses read wrong.

Only the cells a primitive involves are simulated; every other cell is fault-free and reads
back what was written. March elements visit those cells in the element's address order
(logical order, i.e. after the scramble), which is what makes coupling detection depend on
whether the aggressor sits above or below the victim.
"""

from __future__ import annotations

from functools import lru_cache

from .algorithms import Test, background_bit
from .faults import HammerVictim, Primitive, WeakRetention
from .geometry import Geometry


def hammer_dose(test: Test, geo: Geometry, victim_row: int) -> int:
    """Largest activation count a victim row's physical neighbours see in one refresh window.

    The test hammers, for each sampled target row t, the two rows it believes are t's
    neighbours (in physical or in logical address order) `hammer_count` times each.
    """
    nb = set(geo.phys_neighbours(victim_row))
    best = 0
    if test.hammer_adjacency == "physical":
        for t in range(victim_row - 2, victim_row + 3):
            if 0 <= t < geo.rows and t % test.hammer_stride == 0:
                aggressors = {r for r in (t - 1, t + 1) if geo.subarray(r) == geo.subarray(t)}
                best = max(best, len(aggressors & nb))
    else:
        lv = geo.log_row(victim_row)
        for lt in range(lv - 20, lv + 21):
            if 0 <= lt < geo.rows and lt % test.hammer_stride == 0:
                aggressors = {geo.phys_row(r) for r in (lt - 1, lt + 1) if 0 <= r < geo.rows}
                best = max(best, len(aggressors & nb))
    return best * test.hammer_count


def simulate(prim: Primitive, test: Test, geo: Geometry, init: tuple[int, ...]) -> frozenset[int]:
    """Return the roles whose address produced at least one wrong read."""
    if isinstance(prim, (WeakRetention, HammerVictim)):
        return _simulate(prim, test, geo, init)
    return _simulate_cached(_canonical(prim, test, geo), test, init)


def _addr_info(prim: Primitive, test: Test, geo: Geometry):
    lin = [geo.log_row(r) * geo.cols + c for r, c in prim.cells]
    bg = [background_bit(test.background, geo, r, c) for r, c in prim.cells]
    return lin, bg


def _canonical(prim: Primitive, test: Test, geo: Geometry):
    """Everything that determines the outcome of a stateless primitive, as a hashable key."""
    lin, bg = _addr_info(prim, test, geo)
    rank = tuple(sorted(range(len(lin)), key=lambda i: lin[i]))
    return (type(prim), prim.params(), tuple(bg), rank)


@lru_cache(maxsize=None)
def _simulate_cached(key, test: Test, init: tuple[int, ...]) -> frozenset[int]:
    cls, params, bg, rank = key
    n = len(bg)
    # Rebuild an equivalent primitive on dummy cells; only role order and backgrounds matter.
    proto = cls(((0, 0),) * n, *params)
    up = list(rank)
    return _run(proto, test, None, list(init), list(bg), up)


def _simulate(prim, test, geo, init):
    lin, bg = _addr_info(prim, test, geo)
    up = sorted(range(len(lin)), key=lambda i: lin[i])
    return _run(prim, test, geo, list(init), bg, up)


def _run(prim: Primitive, test: Test, geo, st: list[int], bg: list[int], up: list[int]):
    fails: set[int] = set()
    for el in test.elements:
        if el.order == "pause":
            for op in el.ops:
                prim.on_pause(st, op[1], test.temp_c, geo)
            continue
        if el.order == "hammer":
            if isinstance(prim, HammerVictim):
                prim.on_hammer(st, hammer_dose(test, geo, prim.cells[0][0]), geo)
            continue
        order = up if el.order in ("up", "any") else list(reversed(up))
        for role in order:
            cell = prim.access_role(role)
            for op in el.ops:
                expect = op[1] ^ bg[role]
                if op[0] == "w":
                    prim.on_write(st, cell, expect)
                elif prim.on_read(st, cell) != expect:
                    fails.add(role)
    return frozenset(fails)


def guaranteed_detect(prim: Primitive, test: Test, geo: Geometry) -> bool:
    """Detected whatever the power-up contents (the criterion used in march-test theory)."""
    n = len(prim.cells)
    for k in range(1 << n):
        init = tuple((k >> i) & 1 for i in range(n))
        if not simulate(prim, test, geo, init):
            return False
    return True


