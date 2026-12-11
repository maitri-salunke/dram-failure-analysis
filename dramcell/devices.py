"""Access-transistor selection: Id-Vg characteristics and cell leakage paths.

Compares the SKY130 devices that could serve as the DRAM access transistor
and decomposes the storage-node leakage of the chosen device at the bias a
cell actually sees in standby (wordline at VNWL, bitline at VBLP).

Outputs
  results/device_params.csv           Vt, subthreshold swing, Ioff, Ion per device/temperature
  results/cell_leakage_vs_vnwl.csv    storage-node leakage vs negative-wordline level
  docs/figures/access_device.png
"""

from __future__ import annotations

import csv
import math

import numpy as np

from . import plotstyle
from .ngspice import FIGURES, RESULTS, Simulation, read_wrdata, run_many

# name, subcircuit, W (um), L (um), maximum gate voltage used for Ion
CANDIDATES = [
    ("thick-oxide nfet_g5v0d10v5 W/L=0.42/1.0 (chosen)", "sky130_fd_pr__nfet_g5v0d10v5", 0.42, 1.0, 3.3),
    ("thick-oxide nfet_g5v0d10v5 W/L=0.42/0.5", "sky130_fd_pr__nfet_g5v0d10v5", 0.42, 0.5, 3.3),
    ("thin-oxide nfet_01v8 W/L=0.42/0.15", "sky130_fd_pr__nfet_01v8", 0.42, 0.15, 1.8),
]
TEMPS = (25.0, 85.0)
VDS = (0.1, 1.8)
DIFF_EXT = 0.29  # um, source/drain diffusion extension used for AD/PD
# Junction leakage at 25 °C is ~1e-17 A; gmin must stay well below I/V.
LEAK_GMIN = 1e-21


def _diff(w: float) -> str:
    a, p = w * DIFF_EXT, 2 * (w + DIFF_EXT)
    return f"ad={a:.4f} as={a:.4f} pd={p:.3f} ps={p:.3f}"


def _idvg_deck() -> str:
    lines = ["* Id-Vg of access-transistor candidates", ".include run.inc", "Vg g 0 0"]
    for k, (_, sub, w, l, _) in enumerate(CANDIDATES):
        for j, vds in enumerate(VDS):
            lines.append(f"Vd{k}{j} d{k}{j} 0 {vds}")
            lines.append(f"XM{k}{j} d{k}{j} g 0 0 {sub} l={l} w={w} {_diff(w)}")
    vecs = " ".join(f"i(Vd{k}{j})" for k in range(len(CANDIDATES)) for j in range(len(VDS)))
    lines += [".control", "dc Vg -0.8 3.3 0.01", f"wrdata idvg {vecs}", ".endc", ".end"]
    return "\n".join(lines) + "\n"


def _leak_deck() -> str:
    """Storage-node current vs wordline-low level for a stored '1' and '0'."""
    w, l = 0.42, 1.0
    sub = "sky130_fd_pr__nfet_g5v0d10v5"
    return "\n".join(
        [
            "* cell leakage vs negative wordline level",
            ".include run.inc",
            "Vwl wl 0 0",
            "Vbl bl 0 0.9",
            # stored '1': storage node is the drain, bitline the source
            "Vsn1 sn1 0 1.8",
            f"XA1 sn1 wl bl 0 {sub} l={l} w={w} {_diff(w)}",
            # stored '0': bitline is the drain, storage node the source
            "Vsn0 sn0 0 0",
            f"XA0 bl wl sn0 0 {sub} l={l} w={w} {_diff(w)}",
            ".control",
            "dc Vwl -1.2 0.4 0.05",
            "wrdata leak i(Vsn1) i(Vsn0)",
            ".endc",
            ".end",
        ]
    ) + "\n"


def _extract(vg: np.ndarray, i_lin: np.ndarray, i_sat: np.ndarray, w: float, l: float, vg_on: float) -> dict:
    """Constant-current Vt (100 nA * W/L at Vds=0.1 V), minimum swing, Ioff, Ion."""
    i_crit = 100e-9 * w / l
    k = int(np.argmax(i_lin > i_crit))
    vt = vg[k - 1] + (vg[k] - vg[k - 1]) * (math.log(i_crit) - math.log(i_lin[k - 1])) / (
        math.log(i_lin[k]) - math.log(i_lin[k - 1])
    )
    sub = (vg > -0.2) & (vg < vt - 0.1) & (i_sat > 1e-13)
    slope = np.gradient(np.log10(i_sat[sub]), vg[sub])
    ss = 1000.0 / float(np.max(slope)) if slope.size else float("nan")
    ioff = float(np.interp(0.0, vg, i_sat))
    ion = float(np.interp(vg_on, vg, i_sat))
    return {"vt_v": vt, "ss_mv_dec": ss, "ioff_a": ioff, "ion_a": ion}


def main() -> None:
    sims = [
        Simulation("idvg.cir", deck_text=_idvg_deck(), temp_c=t, outputs=("idvg",), gmin=LEAK_GMIN) for t in TEMPS
    ] + [
        Simulation("leak.cir", deck_text=_leak_deck(), temp_c=t, outputs=("leak",), gmin=LEAK_GMIN) for t in TEMPS
    ]
    res = run_many(sims)
    idvg = {t: np.array(read_wrdata(r.files["idvg"])) for t, r in zip(TEMPS, res[:2])}
    leak = {t: np.array(read_wrdata(r.files["leak"])) for t, r in zip(TEMPS, res[2:])}

    RESULTS.mkdir(exist_ok=True)
    rows = []
    curves = {}
    for t, data in idvg.items():
        vg = data[:, 0]
        for k, (name, _, w, l, vg_on) in enumerate(CANDIDATES):
            i_lin = np.abs(data[:, 1 + 2 * (2 * k)])
            i_sat = np.abs(data[:, 1 + 2 * (2 * k + 1)])
            p = _extract(vg, i_lin, i_sat, w, l, vg_on)
            rows.append({"device": name, "temp_c": t, **p})
            curves[(t, k)] = (vg, i_sat)
    with open(RESULTS / "device_params.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

    with open(RESULTS / "cell_leakage_vs_vnwl.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["temp_c", "vnwl_v", "i_leak_store1_a", "i_leak_store0_a"])
        for t, data in leak.items():
            for row in data:
                # current flowing out of the node: '1' discharges, '0' charges
                wr.writerow([t, f"{row[0]:.3f}", f"{-row[1]:.4e}", f"{row[3]:.4e}"])

    plotstyle.apply()
    import matplotlib.pyplot as plt

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.9))
    for k, (name, _sub, _w, _l, vg_max) in enumerate(CANDIDATES):
        for t, ls in zip(TEMPS, ("-", "--")):
            vg, i = curves[(t, k)]
            ok = vg <= vg_max + 1e-9  # do not plot beyond the device's gate rating
            a1.semilogy(vg[ok], i[ok], ls, color=plotstyle.SERIES[k],
                        label=name if t == TEMPS[0] else None, lw=1.6)
    a1.set_xlabel("V$_{GS}$ (V)   [V$_{DS}$ = 1.8 V, V$_{BS}$ = 0]")
    a1.set_ylabel("I$_D$ (A)")
    a1.set_ylim(1e-17, 1e-3)
    a1.set_title("Access-transistor candidates")
    a1.legend(fontsize=7, loc="lower right")

    for t, ls in zip(TEMPS, ("-", "--")):
        d = leak[t]
        a2.semilogy(d[:, 0], -d[:, 1], ls, color=plotstyle.SERIES[0], label="stored '1' (SN = 1.8 V)" if t == TEMPS[0] else None)
        a2.semilogy(d[:, 0], d[:, 3], ls, color=plotstyle.SERIES[1],
                    label="stored '0' (SN = 0 V)" if t == TEMPS[0] else None)
    a2.axvline(-0.4, color=plotstyle.MUTED, lw=1)
    a2.text(-0.38, 1e-18, "VNWL = −0.4 V\n(design point)", fontsize=8, color=plotstyle.INK_2)
    a2.set_xlabel("wordline standby level V$_{NWL}$ (V)   [BL at V$_{BLP}$ = 0.9 V]")
    a2.set_ylabel("storage-node leakage (A)")
    a2.set_title("Cell leakage vs wordline low level")
    fig.suptitle("SKY130 tt corner — solid 25 °C, dashed 85 °C", fontsize=9, color=plotstyle.INK_2, y=0.99)
    a2.set_ylim(1e-19, 1e-9)
    a2.legend(fontsize=7, loc="upper left")
    plotstyle.save(fig, FIGURES / "access_device.png")

    for r in rows:
        print(f"{r['device']:<48} {r['temp_c']:>4.0f}C  Vt={r['vt_v']:.3f} V  SS={r['ss_mv_dec']:.0f} mV/dec  "
              f"Ioff={r['ioff_a']:.2e} A  Ion={r['ion_a']:.2e} A")


if __name__ == "__main__":
    main()
