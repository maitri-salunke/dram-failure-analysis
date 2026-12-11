"""Activate -> sense -> read/write -> restore -> precharge waveforms.

Runs ``full_cycle.cir`` (read '1', write '0', read '0' on the same cell) and
plots the control signals, bitline pair, storage node and local I/O with the
JEDEC-style phases (tRCD, tRAS, tRP) marked.

Outputs
  results/full_cycle_meas.csv
  docs/figures/activate_waveforms.png
"""

from __future__ import annotations

import csv

import numpy as np

from . import plotstyle
from .ngspice import FIGURES, RESULTS, Simulation, read_wrdata, render_params, run

SIGNALS = ["wl", "bleq", "san", "sapb", "csl", "bl", "blb", "sn", "lio", "liob"]


def _param(name: str) -> float:
    """Numeric value of a timing parameter from defaults.inc (e.g. '30n')."""
    for line in render_params().splitlines():
        if line.startswith(f".param {name}="):
            value = line.split("=", 1)[1].strip()
            scale = {"n": 1e-9, "p": 1e-12, "f": 1e-15, "k": 1e3}.get(value[-1], 1.0)
            return float(value.rstrip("npfk")) * scale
    raise KeyError(name)


def main() -> None:
    res = run(Simulation("full_cycle.cir", temp_c=25, outputs=("waves",)))
    data = np.array(read_wrdata(res.files["waves"]))
    t = data[:, 0] * 1e9
    sig = {name: data[:, 1 + 2 * k] for k, name in enumerate(SIGNALS)}

    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "full_cycle_meas.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["measurement", "value"])
        for k, v in sorted(res.meas.items()):
            wr.writerow([k, f"{v:.5g}"])

    twl, tras, trp, trcd, tsen = (_param(p) * 1e9 for p in ("TWL", "TRAS", "TRP", "TRCD", "TSEN"))
    tc = tras + trp

    plotstyle.apply()
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(4, 1, figsize=(10, 8.2), sharex=True,
                             gridspec_kw={"height_ratios": [1.2, 1.3, 1, 1]})
    c = plotstyle.SERIES
    ax = axes[0]
    ax.plot(t, sig["wl"], color=c[0], label="WL (VNWL → VPP)")
    ax.plot(t, sig["bleq"], color=c[6], ls="--", label="EQ (precharge)")
    ax.plot(t, sig["san"], color=c[1], label="SAN (n-latch enable)")
    ax.plot(t, sig["sapb"], color=c[3], lw=1.2, label="SAPB (p-latch enable, active low)")
    ax.plot(t, sig["csl"], color=c[2], label="CSL (column select)")
    ax.set_ylabel("control (V)")
    ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.01, 0.5))

    ax = axes[1]
    ax.plot(t, sig["bl"], color=c[0], label="BL (cell side)")
    ax.plot(t, sig["blb"], color=c[1], label="BLB (reference)")
    ax.set_ylabel("bitlines (V)")
    ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.01, 0.5))

    ax = axes[2]
    ax.plot(t, sig["sn"], color=c[2], label="storage node")
    ax.set_ylabel("cell (V)")
    ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.01, 0.5))

    ax = axes[3]
    ax.plot(t, sig["lio"], color=c[0], label="LIO")
    ax.plot(t, sig["liob"], color=c[1], label="LIOB")
    ax.set_ylabel("local I/O (V)")
    ax.set_xlabel("time (ns)")
    ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.01, 0.5))

    labels = ["READ '1'", "WRITE '0'", "READ '0'"]
    for k in range(3):
        a0 = twl + k * tc
        for ax in axes:
            ax.axvspan(a0, a0 + tras, color="#eef4fc", zorder=0, lw=0)
            ax.axvspan(a0 + tras, a0 + tc, color="#f5f4f1", zorder=0, lw=0)
        top = axes[1]
        top.annotate("", xy=(a0 + trcd, 1.95), xytext=(a0, 1.95),
                     arrowprops={"arrowstyle": "<->", "color": plotstyle.INK_2, "lw": 0.8})
        top.text(a0 + trcd / 2, 2.0, "tRCD", ha="center", fontsize=7.5, color=plotstyle.INK_2)
        top.annotate("", xy=(a0 + tras, 2.25), xytext=(a0, 2.25),
                     arrowprops={"arrowstyle": "<->", "color": plotstyle.INK_2, "lw": 0.8})
        top.text(a0 + tras / 2, 2.3, f"tRAS — {labels[k]}", ha="center", fontsize=7.5, color=plotstyle.INK)
        top.annotate("", xy=(a0 + tc, 2.25), xytext=(a0 + tras, 2.25),
                     arrowprops={"arrowstyle": "<->", "color": plotstyle.INK_2, "lw": 0.8})
        top.text(a0 + tras + trp / 2, 2.3, "tRP", ha="center", fontsize=7.5, color=plotstyle.INK_2)
        axes[1].axvline(a0 + tsen, color=plotstyle.INK_2, lw=0.8, ls=":",
                        label="sense enable" if k == 0 else None)
    axes[1].set_ylim(-0.1, 2.55)
    axes[1].legend(fontsize=7, loc="center left", bbox_to_anchor=(1.01, 0.5))
    m = res.meas
    axes[2].text(
        twl + tc + tras * 0.45, 1.05,
        f"signal at sense: +{m['dv_sense0'] * 1e3:.0f} mV ('1'), {m['dv_sense2'] * 1e3:.0f} mV ('0')\n"
        f"restored '1' = {m['vsn_restore0']:.2f} V, written '0' = {m['vsn_write1']:.2f} V\n"
        f"sense time {m['t_sense0'] * 1e9:.1f} ns, equalise {m['t_eq0'] * 1e9:.1f} ns",
        ha="left", fontsize=7.5, color=plotstyle.INK_2,
    )
    axes[0].set_title("1T1C column, SKY130 tt 25 °C — activate / sense / restore / precharge", pad=8)
    plotstyle.save(fig, FIGURES / "activate_waveforms.png")
    for k, v in sorted(res.meas.items()):
        print(f"{k:>14} = {v:.4g}")


if __name__ == "__main__":
    main()
