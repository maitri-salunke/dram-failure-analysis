"""Array model, march engine and fault-coverage theory."""

import random

import pytest

from dramsim import algorithms as A
from dramsim import faults as F
from dramsim.engine import guaranteed_detect, hammer_dose, simulate
from dramsim.geometry import Geometry

GEO = Geometry()


def test_scramble_is_an_involution_and_breaks_some_adjacency():
    assert all(GEO.log_row(GEO.phys_row(r)) == r for r in range(GEO.rows))
    broken = sum(abs(GEO.phys_row(r + 1) - GEO.phys_row(r)) != 1 for r in range(GEO.rows - 1))
    assert 0 < broken < GEO.rows


def test_true_and_anti_cells_alternate_by_subarray():
    r0, r1 = 0, GEO.rows_per_sa
    assert GEO.charged_value(r0) != GEO.charged_value(r1)


def test_neighbours_stay_inside_subarray():
    edge = GEO.rows_per_sa - 1
    assert GEO.phys_neighbours(edge) == [edge - 1]


def test_march_lengths():
    assert A.march("x", A.MATS_PLUS).ops_per_cell == 5
    assert A.march("x", A.MARCH_C_MINUS).ops_per_cell == 10
    assert A.march("x", A.MARCH_SS).ops_per_cell == 22


def test_fault_free_cell_never_fails():
    prim = F.Primitive(((10, 10),))
    for t in A.standard_catalogue():
        assert not simulate(prim, t, GEO, (1,))


@pytest.mark.parametrize("prim", [
    F.StuckAt(((5, 5),), 0), F.StuckAt(((5, 5),), 1),
    F.Transition(((5, 5),), True), F.Transition(((5, 5),), False),
])
def test_march_c_minus_detects_single_cell_faults(prim):
    assert guaranteed_detect(prim, A.march("March C-", A.MARCH_C_MINUS), GEO)


def test_mats_plus_misses_falling_transition():
    # MATS+ never reads a cell after its final 1 -> 0 write, so a TF-down can escape.
    prim = F.Transition(((5, 5),), False)
    assert not guaranteed_detect(prim, A.march("MATS+", A.MATS_PLUS), GEO)


def _random_coupling(rnd):
    r, c = rnd.randrange(GEO.rows), rnd.randrange(GEO.cols - 1)
    cells = ((r, c), (r, c + 1)) if rnd.random() < 0.5 else ((r, c + 1), (r, c))
    kind = rnd.randrange(3)
    if kind == 0:
        return F.CouplingInversion(cells, rnd.random() < 0.5)
    if kind == 1:
        return F.CouplingIdempotent(cells, rnd.random() < 0.5, rnd.randrange(2))
    return F.CouplingState(cells, rnd.randrange(2), rnd.randrange(2))


def test_march_c_minus_detects_all_unlinked_coupling_faults():
    rnd = random.Random(0)
    t = A.march("March C-", A.MARCH_C_MINUS)
    assert all(guaranteed_detect(_random_coupling(rnd), t, GEO) for _ in range(200))


def test_address_alias_detected_by_march_but_not_solid_scan():
    prim = F.AddressAlias(((100, 3), (100, 4)))
    assert guaranteed_detect(prim, A.march("March C-", A.MARCH_C_MINUS), GEO)
    assert not guaranteed_detect(prim, A.march("Scan", A.SCAN, "solid"), GEO)


def test_retention_fails_only_when_charged_and_pause_exceeds_retention():
    row = 0  # true-cell subarray: logical 1 is charged
    weak = F.WeakRetention(((row, 0),), t85_ms=100.0)
    assert simulate(weak, A.retention(128, 85.0), GEO, (0,))
    assert not simulate(weak, A.retention(64, 85.0), GEO, (0,))
    # Cold test: retention is 2**6 times longer at 25 C, so a 1 s pause misses it.
    assert not simulate(weak, A.retention(1024, 25.0), GEO, (0,))


def test_vrt_cell_can_hide_during_test():
    hidden = F.WeakRetention(((0, 0),), t85_ms=50.0, test_factor=4.0)
    assert not simulate(hidden, A.retention(64, 85.0), GEO, (0,))
    assert simulate(hidden, A.retention(256, 85.0), GEO, (0,))


def test_physical_hammer_double_sided_dose():
    victim = 40  # rows 39 and 41 are its physical neighbours
    t = A.hammer(25_000, "physical")
    assert hammer_dose(t, GEO, victim) == 50_000


def test_logical_hammer_misses_scrambled_neighbours():
    t_log, t_phys = A.hammer(25_000, "logical"), A.hammer(25_000, "physical")
    doses = [hammer_dose(t_log, GEO, r) for r in range(16, 64)]
    assert min(doses) < 50_000
    assert all(hammer_dose(t_phys, GEO, r) == 50_000 for r in range(16, 64) if r % 512 not in (0, 511))
