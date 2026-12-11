"""Fail-bit-map classification, repair allocation and flow evaluation."""

import random
from itertools import combinations

from dramsim import algorithms as A
from dramsim import faults as F
from dramsim.bitmap import run_die
from dramsim.die import Die, _hard_defect
from dramsim.efa import classify
from dramsim.geometry import Geometry
from dramsim.repair import Spares, repair_subarray

GEO = Geometry()
TESTS = A.standard_catalogue()


def _classify_one(cause, seed=0):
    d = _hard_defect(cause, GEO, random.Random(seed))
    res = run_die(Die(0, [d]), TESTS, GEO)
    sigs = classify(res.fails, TESTS, GEO)
    return {s.cause for s in sigs}


def test_line_and_cluster_signatures_map_to_their_root_cause():
    for cause in ("wl_open", "wl_short", "bl_short", "sense_amp", "row_decoder", "particle"):
        for seed in range(3):
            assert _classify_one(cause, seed) == {cause}, (cause, seed)


def test_retention_and_hammer_bits_are_separated_by_test_condition():
    die = Die(0, [
        F.Defect("weak_retention", [F.WeakRetention(((3, 3),), 50.0)]),
        F.Defect("row_hammer", [F.HammerVictim(((40, 7),), 30_000)]),
    ])
    sigs = classify(run_die(die, TESTS, GEO).fails, TESTS, GEO)
    assert {s.cause for s in sigs} == {"weak_retention", "row_hammer"}


def _brute_force(fails, R, C):
    rows = sorted({r for r, _ in fails})
    cols = sorted({c for _, c in fails})
    for nr in range(min(R, len(rows)) + 1):
        for rs in combinations(rows, nr):
            left = [x for x in fails if x[0] not in rs]
            need = {c for _, c in left}
            if len(need) <= C:
                return True
    return False


def test_exact_repair_matches_brute_force():
    rnd = random.Random(5)
    for _ in range(300):
        fails = {(rnd.randrange(12), rnd.randrange(12)) for _ in range(rnd.randrange(1, 14))}
        sp = Spares(rnd.randrange(0, 4), rnd.randrange(0, 4))
        assert repair_subarray(fails, sp).ok == _brute_force(fails, sp.rows, sp.cols)


def test_greedy_can_fail_where_exact_succeeds():
    # Rows 0 and 4 plus columns 0 and 4 cover everything; picking the fullest line first
    # (several ties at two fails) spends spares on lines that do not lead to a cover.
    fails = {(0, 2), (0, 5), (1, 0), (1, 4), (3, 0), (3, 4), (4, 1)}
    sp = Spares(rows=2, cols=2)
    assert repair_subarray(fails, sp, "exact").ok
    assert not repair_subarray(fails, sp, "greedy").ok


def test_must_repair_takes_full_rows():
    fails = {(7, c) for c in range(20)}
    res = repair_subarray(fails, Spares(1, 4))
    assert res.ok and res.rows == {7} and not res.cols
