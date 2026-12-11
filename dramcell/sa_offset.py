"""Sense-amplifier input offset by Monte Carlo with SKY130 mismatch models.

Method
------
One netlist holds ``N`` independent sense-amplifier instances (latch, latch
drivers, bitline capacitances). With the ``tt_mm`` library section every
MOSFET instance draws its own mismatch parameters, and a fixed ``seed``
makes the draws identical from run to run, so the same population can be
probed repeatedly. Each instance gets its own initial bitline differential
``dV``; after the n- and p-latches fire, the sign of BL - BLB is the
decision. A per-instance bisection on ``dV`` converges to the input offset
(the differential at which the decision flips).

As a cross-check, the threshold-voltage mismatch of the sensing NMOS is
measured on its own (constant-current Vt of ``N`` single devices) and the
Pelgrom-style prediction sigma_os ~ sqrt(2) * sigma_Vt,n is compared with the
full-latch result.

Outputs
  results/sa_offset_mc.csv      column ``offset_mv``, one row per instance
  results/sa_offset_summary.json
  docs/figures/sa_offset.png
"""

from __future__ import annotations

import csv
import json
import math
import os
import sys

import numpy as np
from scipy import stats

from . import plotstyle
from .ngspice import FIGURES, RESULTS, Simulation, read_wrdata, render_params, run, run_many

SEED = 20241
BISECT_STEPS = 10
CHUNK = 100  # sense amplifiers per netlist
SPAN = 0.06  # V, initial bracket +-60 mV
FAIL_TARGET = 1e-9  # per-read failure probability that defines the sensing limit


def _n_instances() -> int:
    return 100 if os.environ.get("QUICK") else 1000


def _param(name: str) -> str:
    for line in render_params().splitlines():
        if line.startswith(f".param {name}="):
            return line.split("=", 1)[1].strip()
    raise KeyError(name)


def _sa_deck(dv: np.ndarray) -> str:
    """N sense amplifiers; instance k starts with BL - BLB = dv[k]."""
    lines = [
        "* sense-amplifier offset Monte Carlo",
        ".include run.inc",
        ".include params.inc",
        "VVDD vdd 0 {VDD}",
        # n-latch fires at 0.5 ns, p-latch 1 ns later (same skew as the column)
        "VSAN san 0 PWL(0 0 0.5n 0 0.7n {VDD})",
        "VSAP sapb 0 PWL(0 {VDD} {0.5n+TSEP} {VDD} {0.7n+TSEP} 0)",
    ]
    ics = []
    for k, d in enumerate(dv):
        lines += [
            f"XN1_{k} bl{k} blb{k} ns{k} 0 sky130_fd_pr__nfet_01v8 l={{LSN}} w={{WSN}}",
            f"XN2_{k} blb{k} bl{k} ns{k} 0 sky130_fd_pr__nfet_01v8 l={{LSN}} w={{WSN}}",
            f"XP1_{k} bl{k} blb{k} ps{k} vdd sky130_fd_pr__pfet_01v8 l={{LSP}} w={{WSP}}",
            f"XP2_{k} blb{k} bl{k} ps{k} vdd sky130_fd_pr__pfet_01v8 l={{LSP}} w={{WSP}}",
            f"XDN_{k} ns{k} san 0 0 sky130_fd_pr__nfet_01v8 l=0.15 w=1.0",
            f"XDP_{k} ps{k} sapb vdd vdd sky130_fd_pr__pfet_01v8 l=0.15 w=2.0",
            f"CB_{k} bl{k} 0 {{CBL}}",
            f"CBB_{k} blb{k} 0 {{CBL}}",
        ]
        ics.append(
            f".ic v(bl{k})={{VBLP+{d / 2:.6e}}} v(blb{k})={{VBLP-{d / 2:.6e}}} "
            f"v(ns{k})={{VBLP}} v(ps{k})={{VBLP}}"
        )
    lines += ics
    lines.append(".tran 50p 12n uic")
    # par() is limited to 99 uses per deck, so measure BL alone: a resolved
    # latch leaves it at a rail.
    lines += [f".meas tran d{k} FIND v(bl{k}) AT=11.9n" for k in range(len(dv))]
    lines.append(".end")
    return "\n".join(lines) + "\n"


def _decide(dv: np.ndarray) -> np.ndarray:
    """True where instance k resolves to BL high for its input dv[k].

    The population is split into netlists of ``CHUNK`` instances, each with
    its own fixed seed, which run as parallel ngspice processes.
    """
    chunks = [dv[i:i + CHUNK] for i in range(0, dv.size, CHUNK)]
    sims = [
        Simulation("sa_mc.cir", deck_text=_sa_deck(part), corner="tt_mm", temp_c=25, seed=SEED + j)
        for j, part in enumerate(chunks)
    ]
    vdd = float(_param("VDD"))
    out = np.concatenate([
        np.array([res[f"d{k}"] for k in range(part.size)])
        for res, part in zip(run_many(sims), chunks)
    ]) - vdd / 2
    # Inputs within a fraction of a millivolt of the offset leave the latch
    # near-metastable at the end of the window; it is still moving toward its
    # decision, so the sign is used. Only an exactly balanced latch is ambiguous.
    if np.any(out == 0.0):
        raise RuntimeError("perfectly balanced latch: decision undefined")
    return out > 0


def offset_population() -> np.ndarray:
    """Input offsets (V) of the sense-amplifier population by bisection."""
    n = _n_instances()
    lo = np.full(n, -SPAN)
    hi = np.full(n, SPAN)
    if not (np.all(_decide(hi)) and not np.any(_decide(lo))):
        raise RuntimeError("offset outside the +-60 mV bracket for some instances")
    for _ in range(BISECT_STEPS):
        mid = (lo + hi) / 2
        up = _decide(mid)
        hi = np.where(up, mid, hi)
        lo = np.where(up, lo, mid)
    return (lo + hi) / 2


def _vt_deck(n: int) -> str:
    lines = ["* Vt mismatch of the sense NMOS", ".include run.inc", ".include params.inc",
             "Vg g 0 0", "Vd d 0 0.05"]
    for k in range(n):
        lines += [f"Vm{k} d d{k} 0", f"XM{k} d{k} g 0 0 sky130_fd_pr__nfet_01v8 l={{LSN}} w={{WSN}}"]
    lines += [".control", "dc Vg 0.2 0.9 0.002",
              "wrdata ivt " + " ".join(f"i(Vm{k})" for k in range(n)), ".endc", ".end"]
    return "\n".join(lines) + "\n"


def vt_sigma() -> dict[str, float]:
    """Standard deviation (V) of the sense NMOS threshold voltage.

    Vt is extracted by the constant-current method at two criteria:
    100 nA*W/L (moderate inversion, sensitive to subthreshold-slope
    mismatch) and 1 uA*W/L (closer to the latch's operating point when the
    n-latch starts to pull its bitline down).
    """
    n = _n_instances()
    res = run(Simulation("vt_mc.cir", deck_text=_vt_deck(n), corner="tt_mm", temp_c=25,
                         seed=SEED + 1, outputs=("ivt",)))
    data = np.array(read_wrdata(res.files["ivt"]))
    vg = data[:, 0]
    w, l = float(_param("WSN")), float(_param("LSN"))
    out = {}
    for label, i_unit in (("100nA", 100e-9), ("1uA", 1e-6)):
        i_crit = i_unit * w / l
        vts = []
        for k in range(n):
            i = data[:, 1 + 2 * k]
            j = int(np.argmax(i > i_crit))
            vts.append(vg[j - 1] + (vg[j] - vg[j - 1]) * math.log(i_crit / i[j - 1]) / math.log(i[j] / i[j - 1]))
        out[label] = float(np.std(vts, ddof=1))
    return out


def fail_probability(signal_v: np.ndarray, mu: float, sigma: float) -> np.ndarray:
    """P(read error) for a '1' with bitline signal ``signal_v`` > 0 (Gaussian offset)."""
    return stats.norm.sf((signal_v - mu) / sigma)


def main() -> None:
    # ``--reuse`` re-analyses the offsets stored by a previous full run
    # (the bisection is the expensive part: ~11 x 10 ngspice runs).
    if "--reuse" in sys.argv and (RESULTS / "sa_offset_mc.csv").exists():
        with open(RESULTS / "sa_offset_mc.csv") as fh:
            offsets = np.array([float(r["offset_mv"]) * 1e-3 for r in csv.DictReader(fh)])
    else:
        offsets = offset_population()
    vt = vt_sigma()
    sig_vt = vt["1uA"]
    mu, sd = float(np.mean(offsets)), float(np.std(offsets, ddof=1))
    n = offsets.size
    # 95 % confidence interval of sigma from the chi-square distribution
    ci = (sd * math.sqrt((n - 1) / stats.chi2.ppf(0.975, n - 1)),
          sd * math.sqrt((n - 1) / stats.chi2.ppf(0.025, n - 1)))
    shapiro_p = float(stats.shapiro(offsets).pvalue) if n <= 5000 else float("nan")
    z = stats.norm.isf(FAIL_TARGET)
    sense_limit = abs(mu) + z * sd

    with open(RESULTS / "sa_offset_mc.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["offset_mv"])
        wr.writerows([[f"{o * 1e3:.4f}"] for o in offsets])

    nominal = json.loads((RESULTS / "charge_share_summary.json").read_text())
    s1 = nominal["signal_nominal_spice_1_mv"] * 1e-3
    s0 = -nominal["signal_nominal_spice_0_mv"] * 1e-3
    summary = {
        "instances": n,
        "seed": SEED,
        "offset_mean_mv": mu * 1e3,
        "offset_sigma_mv": sd * 1e3,
        "offset_sigma_ci95_mv": [ci[0] * 1e3, ci[1] * 1e3],
        "offset_min_mv": float(offsets.min() * 1e3),
        "offset_max_mv": float(offsets.max() * 1e3),
        "shapiro_wilk_p": shapiro_p,
        "sense_nmos_vt_sigma_mv_at_100nA_per_sq": vt["100nA"] * 1e3,
        "sense_nmos_vt_sigma_mv_at_1uA_per_sq": vt["1uA"] * 1e3,
        "pelgrom_prediction_sigma_mv": math.sqrt(2) * sig_vt * 1e3,
        "fail_target_per_read": FAIL_TARGET,
        "sense_limit_mv": sense_limit * 1e3,
        "fail_prob_nominal_read1": float(fail_probability(np.array([s1]), mu, sd)[0]),
        "fail_prob_nominal_read0": float(stats.norm.cdf((-s0 - mu) / sd)),
        "nominal_margin_sigmas_read1": (s1 - mu) / sd,
        "nominal_margin_sigmas_read0": (s0 + mu) / sd,
    }
    (RESULTS / "sa_offset_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    plotstyle.apply()
    import matplotlib.pyplot as plt

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.9))
    c = plotstyle.SERIES
    a1.hist(offsets * 1e3, bins=30, color=c[0], alpha=0.85, edgecolor=plotstyle.SURFACE, density=True,
            label=f"SPICE Monte Carlo, N = {n}")
    x = np.linspace(offsets.min(), offsets.max(), 300)
    a1.plot(x * 1e3, stats.norm.pdf(x, mu, sd) * 1e-3, color=c[1],
            label=f"normal fit: μ = {mu * 1e3:.2f} mV, σ = {sd * 1e3:.2f} mV")
    a1.set_xlabel("sense-amplifier input offset (mV)")
    a1.set_ylabel("density (1/mV)")
    a1.set_title("Latch offset (SKY130 tt_mm, 25 °C)")
    a1.legend(fontsize=7.5, loc="upper left")
    a1.text(0.98, 0.70, f"√2·σVt(n) = {math.sqrt(2) * sig_vt * 1e3:.2f} mV\n(Pelgrom estimate)",
            transform=a1.transAxes, ha="right", fontsize=7.5, color=plotstyle.INK_2)

    sig = np.linspace(0.0, 0.2, 400)
    a2.semilogy(sig * 1e3, fail_probability(sig, mu, sd), color=c[0], label="Gaussian fit")
    emp_x = np.sort(offsets)
    emp = 1 - np.arange(1, n + 1) / (n + 1)
    a2.semilogy(emp_x * 1e3, emp, ".", color=c[1], ms=3, label="empirical (MC samples)")
    a2.axhline(FAIL_TARGET, color=plotstyle.MUTED, lw=0.8, ls="--")
    a2.axvline(sense_limit * 1e3, color=plotstyle.CRITICAL, lw=1)
    a2.text(sense_limit * 1e3 + 3, 1e-3, f"sensing limit\n{sense_limit * 1e3:.0f} mV @ 1e-9/read",
            fontsize=7.5, color=plotstyle.INK)
    a2.axvline(s0 * 1e3, color=plotstyle.INK_2, lw=0.8, ls=":")
    a2.axvline(s1 * 1e3, color=plotstyle.INK_2, lw=0.8, ls=":")
    a2.text(s0 * 1e3 - 2, 1e-12, f"nominal\n'0' {s0 * 1e3:.0f} mV", ha="right", fontsize=7.5, color=plotstyle.INK_2)
    a2.text(s1 * 1e3 + 2, 1e-12, f"nominal\n'1' {s1 * 1e3:.0f} mV", fontsize=7.5, color=plotstyle.INK_2)
    a2.set_ylim(1e-15, 1.5)
    a2.set_xlim(0, 200)
    a2.set_xlabel("bitline signal |ΔV| at sense enable (mV)")
    a2.set_ylabel("P(read error)")
    a2.set_title("Read-failure probability vs signal")
    a2.legend(fontsize=7.5, loc="upper right")
    plotstyle.save(fig, FIGURES / "sa_offset.png")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
