"""Run a test flow on a die and collect its fail bit map (physical cell -> tests that failed)."""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from .algorithms import Test
from .die import Die
from .engine import simulate
from .geometry import Geometry

Cell = tuple[int, int]


@dataclass
class DieResult:
    die: Die
    tests: list[Test]
    # cell -> indices (into `tests`) of the tests in which a read at that cell failed
    fails: dict[Cell, set[int]] = field(default_factory=dict)
    # defect index -> its failing cells, per test index
    defect_fails: list[dict[int, set[Cell]]] = field(default_factory=list)

    def cells_failing(self, test_ids=None) -> set[Cell]:
        if test_ids is None:
            return set(self.fails)
        s = set(test_ids)
        return {c for c, t in self.fails.items() if t & s}

    def detected(self, defect_idx: int, test_ids) -> bool:
        df = self.defect_fails[defect_idx]
        return any(df.get(t) for t in test_ids)


def run_die(die: Die, tests: list[Test], geo: Geometry, seed: int = 0) -> DieResult:
    """Apply every test to every primitive of every defect (fault-free cells never fail)."""
    res = DieResult(die, list(tests))
    rng = random.Random(seed * 7919 + die.index)
    for d in die.defects:
        per_test: dict[int, set[Cell]] = {}
        for prim in d.primitives:
            init = tuple(rng.randrange(2) for _ in prim.cells)   # power-up contents
            for ti, t in enumerate(tests):
                roles = simulate(prim, t, geo, init)
                for role in roles:
                    cell = prim.cells[role]
                    per_test.setdefault(ti, set()).add(cell)
                    res.fails.setdefault(cell, set()).add(ti)
        res.defect_fails.append(per_test)
    return res
