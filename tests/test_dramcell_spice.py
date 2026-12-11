"""Integration checks that run ngspice on the column netlist.

Skipped when ngspice or the generated SKY130 library is not available.
"""

import shutil

import pytest

from dramcell import charge_share
from dramcell.ngspice import LIBRARY, Simulation, run

pytestmark = pytest.mark.skipif(
    shutil.which("ngspice") is None or not LIBRARY.exists(),
    reason="needs ngspice and build/sky130_dram.lib (make lib)",
)


@pytest.fixture(scope="module")
def reads():
    return {v: run(Simulation("read_cycle.cir", params={"VCELL0": v}, temp_c=25)) for v in (1.8, 0)}


def test_read_cycle_resolves_both_values(reads):
    assert reads[1.8]["dv_lio"] > 1.0
    assert reads[0]["dv_lio"] < -1.0


def test_signal_matches_charge_sharing_within_five_percent(reads):
    half = (reads[1.8]["dv_sense"] - reads[0]["dv_sense"]) / 2
    assert half == pytest.approx(charge_share.analytical_signal(1.8, 20e-15), rel=0.05)


def test_read_restores_the_cell(reads):
    assert reads[1.8]["v_restore"] > 1.7
    assert reads[0]["v_restore"] < 0.1


def test_bitlines_equalise_within_trp(reads):
    for r in reads.values():
        assert abs(r["dv_pre"]) < 0.005
