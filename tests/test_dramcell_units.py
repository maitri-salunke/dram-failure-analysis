"""Unit tests for the circuit-study helpers that do not need ngspice."""

import math

import numpy as np
import pytest

from dramcell import charge_share, retention, sa_offset, shmoo
from dramcell.ngspice import render_params


def test_render_params_overrides_one_line():
    text = render_params({"VDD": 1.5, "TRCD": "7n"})
    assert ".param VDD=1.5" in text
    assert ".param TRCD=7n" in text
    assert text.count(".param VDD=") == 1


def test_render_params_rejects_unknown_names():
    with pytest.raises(KeyError):
        render_params({"VDDX": 1.0})


def test_analytical_charge_sharing():
    # 20 fF on 85 fF from a full '1' at 1.8 V with 0.9 V precharge
    assert charge_share.analytical_signal(1.8, 20e-15) == pytest.approx(0.9 * 20 / 105)
    assert charge_share.analytical_signal(0.0, 20e-15) == pytest.approx(-0.9 * 20 / 105)


def test_time_to_limit_constant_current():
    v = np.linspace(-0.1, 1.8, 96)
    i = np.full_like(v, 1e-13)  # 0.1 pA leaving the node
    t = retention.time_to_limit(v, i, 1.7, 1.2, cs=20e-15)
    assert t == pytest.approx(20e-15 * 0.5 / 1e-13, rel=1e-6)


def test_time_to_limit_stalls_when_current_reverses():
    v = np.linspace(-0.1, 1.8, 96)
    i = np.where(v > 0.5, 1e-13, -1e-13)  # node settles at 0.5 V
    assert retention.time_to_limit(v, i, 1.7, 0.3) == retention.T_CAP


def test_ni_ratio_reference_and_activation():
    assert retention.ni_ratio(26.85) == pytest.approx(1.0, rel=1e-6)
    # n_i ~ exp(-Eg/2kT): an effective activation energy close to Eg/2
    t1, t2 = 85.0, 95.0
    ea = math.log(retention.ni_ratio(t2) / retention.ni_ratio(t1)) * retention.K_B / (
        1 / (t1 + 273.15) - 1 / (t2 + 273.15))
    assert 0.55 < ea < 0.75


def test_cell_population_weights():
    cells = retention.draw_cells(100, 20, seed=1)
    assert cells["weight"].sum() == pytest.approx(1.0)
    assert cells["tail"].sum() == 20
    assert np.all(cells["gamma"][:100] == 1.0)


def test_read_fail_probability():
    p = sa_offset.fail_probability(np.array([0.0, 0.03]), mu=0.0, sigma=0.005)
    assert p[0] == pytest.approx(0.5)
    assert p[1] == pytest.approx(9.87e-10, rel=1e-2)  # 6 sigma


def test_shmoo_boundary_requires_all_longer_trcd_to_pass():
    vdd = np.array([1.2, 1.8])
    trcd = np.array([2.0, 3.0, 4.0, 5.0])
    grid = np.array([[0, 2, 0, 2], [0, 2, 2, 2]])
    b = shmoo.boundary(vdd, trcd, grid)
    assert b == {"1.20": 5.0, "1.80": 3.0}
