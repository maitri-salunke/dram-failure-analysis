"""Charge-sharing signal vs Cs/Cbl, checked against the analytical result.

Reads the sweeps produced by ``spice/scripts/sweep_charge_share.sh``:

* ``results/charge_share.csv`` -- signal at sense enable for a stored '1' and
  '0' as the storage capacitance is swept with Cbl fixed;
* ``results/vpp_sweep.csv`` -- level written into the cell and the resulting
  read signal as the boosted wordline level VPP is swept.

The analytical charge-sharing signal is

    dV_BL = (V_cell - V_BLP) * Cs / (Cs + Cbl).

The SPICE signal also contains a common-mode shift from the wordline edge
coupling into the bitline through the access device's gate-drain overlap;
it is removed by comparing the differential half-signal (dV1 - dV0) / 2.

Outputs
  results/charge_share_check.csv
  docs/figures/charge_sharing.png
"""

from __future__ import annotations

import csv
import json

import numpy as np

from . import plotstyle
from .ngspice import FIGURES, RESULTS

VDD = 1.8
VBLP = VDD / 2
CBL = 85e-15
CS_NOM = 20e-15


def analytical_signal(v_cell: float | np.ndarray, cs: float | np.ndarray, cbl: float = CBL,
                      v_pre: float = VBLP) -> float | np.ndarray:
    """Ideal charge-sharing bitline signal (V)."""
    return (v_cell - v_pre) * cs / (cs + cbl)


def _read(path: str) -> list[dict[str, float]]:
    with open(RESULTS / path) as fh:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(fh)]


def main() -> None:
    rows = _read("charge_share.csv")
    cs = np.array(sorted({r["cs_f"] for r in rows}))
    dv1 = np.array([next(r["dv_sense_v"] for r in rows if r["cs_f"] == c and r["vcell0"] > 0) for c in cs])
    dv0 = np.array([next(r["dv_sense_v"] for r in rows if r["cs_f"] == c and r["vcell0"] == 0) for c in cs])
    half = (dv1 - dv0) / 2
    common = (dv1 + dv0) / 2
    ideal = analytical_signal(VDD, cs)
    rel_err = (half - ideal) / ideal

    with open(RESULTS / "charge_share_check.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["cs_f", "cs_over_cbl", "dv1_spice_v", "dv0_spice_v", "half_signal_v",
                     "analytical_v", "rel_error", "wl_coupling_offset_v"])
        for k in range(len(cs)):
            wr.writerow([f"{cs[k]:.3e}", f"{cs[k] / CBL:.4f}", f"{dv1[k]:.5f}", f"{dv0[k]:.5f}",
                         f"{half[k]:.5f}", f"{ideal[k]:.5f}", f"{rel_err[k]:+.4f}", f"{common[k]:.5f}"])

    vpp_rows = _read("vpp_sweep.csv")
    vpp = np.array([r["vpp_v"] for r in vpp_rows])
    v_written = np.array([r["v_written_v"] for r in vpp_rows])
    dv_vpp = np.array([r["dv_sense_v"] for r in vpp_rows])
    # smallest VPP that writes within 50 mV of the best achievable level
    full = vpp[np.argmax(v_written >= v_written.max() - 0.05)]

    # Effective bitline capacitance that reproduces the SPICE half-signal:
    # least-squares fit of half = 0.9 * Cs / (Cs + Cbl_eff).
    from scipy.optimize import curve_fit

    (cbl_eff,), _ = curve_fit(lambda c, cb: analytical_signal(VDD, c, cb), cs, half, p0=[CBL])

    k_nom = int(np.argmin(abs(cs - CS_NOM)))
    summary = {
        "signal_nominal_spice_1_mv": dv1[k_nom] * 1e3,
        "signal_nominal_spice_0_mv": dv0[k_nom] * 1e3,
        "half_signal_nominal_mv": half[k_nom] * 1e3,
        "analytical_nominal_mv": ideal[k_nom] * 1e3,
        "max_abs_rel_error_half_signal": float(np.max(abs(rel_err))),
        "wl_coupling_offset_mv_mean": float(np.mean(common) * 1e3),
        "fitted_effective_cbl_ff": float(cbl_eff * 1e15),
        "vpp_for_full_write_v": float(full),
        "written_level_at_vpp_3v3": float(np.interp(3.3, vpp, v_written)),
    }
    (RESULTS / "charge_share_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    plotstyle.apply()
    import matplotlib.pyplot as plt

    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(13, 3.9))
    ratio = cs / CBL
    r_fine = np.linspace(ratio.min(), ratio.max(), 200)
    c = plotstyle.SERIES
    a1.plot(r_fine, analytical_signal(VDD, r_fine * CBL) * 1e3, color=plotstyle.INK_2, lw=1.2,
            label="analytical (V$_{cell}$−V$_{BLP}$)·Cs/(Cs+Cbl)")
    a1.plot(r_fine, -analytical_signal(VDD, r_fine * CBL) * 1e3, color=plotstyle.INK_2, lw=1.2)
    a1.plot(ratio, dv1 * 1e3, "o", color=c[0], ms=4.5, label="SPICE, stored '1'")
    a1.plot(ratio, dv0 * 1e3, "s", color=c[1], ms=4.5, label="SPICE, stored '0'")
    a1.plot(ratio, half * 1e3, "^", color=c[2], ms=4.5, label="SPICE (dV1 − dV0)/2")
    a1.axvline(CS_NOM / CBL, color=plotstyle.MUTED, lw=0.8, ls=":")
    a1.text(CS_NOM / CBL + 0.01, -45, "design point\nCs = 20 fF, Cbl = 85 fF", fontsize=7.5, color=plotstyle.INK_2)
    a1.axhline(0, color=plotstyle.INK_2, lw=0.6)
    a1.set_xlabel("transfer ratio Cs / Cbl")
    a1.set_ylabel("bitline signal at sense enable (mV)")
    a1.set_title("Charge sharing: SPICE vs analytical")
    a1.legend(fontsize=7, loc="upper left")

    a2.plot(vpp, v_written, "o-", color=c[0], ms=3.5)
    a2.axhline(VDD, color=plotstyle.MUTED, lw=0.8, ls="--")
    a2.text(3.55, VDD - 0.05, "VDD", ha="right", fontsize=7.5, color=plotstyle.INK_2)
    a2.set_ylabel("'1' level written into a '0' cell (V)")
    a2.set_title("Written level vs wordline high")
    a3.plot(vpp, dv_vpp * 1e3, "s-", color=c[1], ms=3.5)
    a3.set_ylabel("read signal on next activate (mV)")
    a3.set_title("Resulting read signal")
    for ax in (a2, a3):
        ax.axvline(3.3, color=plotstyle.MUTED, lw=0.8, ls=":")
        ax.set_xlabel("wordline high level VPP (V)")
    a3.text(3.25, 20, "VPP = 3.3 V\n(design)", fontsize=7.5, ha="right", color=plotstyle.INK_2)
    plotstyle.save(fig, FIGURES / "charge_sharing.png")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
