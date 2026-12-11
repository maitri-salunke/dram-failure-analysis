"""Data retention vs temperature and a Monte Carlo retention-time distribution.

Leakage model (all evaluated by ngspice)
----------------------------------------
For every simulated cell the storage node is swept from -0.1 V to 1.8 V with
the wordline at VNWL and the bitline at VBLP (standby), and the net current
leaving the node is recorded at 25-95 C. It contains:

* subthreshold conduction of the access transistor to the bitline and its
  storage-node junction diffusion current -- both from the SKY130 BSIM4
  model of ``nfet_g5v0d10v5`` (``tt_mm`` section, so each cell draws its own
  mismatch: the thick-oxide model varies ``voff``/``nfactor``/``toxe``);
* a Shockley-Read-Hall generation current in the junction depletion region,
  which the SKY130 junction model does not include. It is added as a
  behavioural current source

      I_gen = q * n_i(T) * A_j * W_dep(V) / (2 * tau_g) * Gamma,
      W_dep(V) = W_0 * sqrt((V + V_bi) / V_bi),

  with n_i(T) from the Varshni band gap. ``tau_g`` is log-normal over all
  cells. A small population of "tail" cells carries a trap-assisted
  (field-enhanced) multiplier ``Gamma`` -- the mechanism Hamamoto et al.
  (1998) and Kim & Lee (2009) identify for the retention tail.

Retention time
--------------
dV/dt = -I(V)/Cs is integrated from the restored level (taken from the
full-cycle simulation) until the read signal
dV_BL = a (V - V_BLP) + b falls to the sensing limit, where ``a`` and ``b``
(transfer ratio and wordline-coupling offset) come from the charge-sharing
sweep, and the limit is the sense-amplifier offset requirement from the
Monte Carlo plus a fixed budget for non-mismatch noise. A cell's retention
time is the worse of its '1' and '0' states. A direct transient simulation
of the nominal cell checks the integration.

Outputs
  results/retention_mc.csv        temp_c, retention_ms  (one row per cell and temperature)
  results/retention_mc_cells.csv  per-cell details incl. population and sampling weight
  results/retention_summary.json
  docs/figures/retention.png
"""

from __future__ import annotations

import csv
import json
import math
import os

import numpy as np

from . import plotstyle
from .ngspice import FIGURES, RESULTS, Simulation, read_wrdata, run, run_many

TEMPS = (25.0, 45.0, 65.0, 85.0, 95.0)
SEED = 7031
CHUNK = 250
CS = 20e-15
VBLP = 0.9
V_SWEEP = (-0.1, 1.8, 0.02)
GMIN = 1e-21
T_CAP = 1e4  # s; retention reported as this when the node never reaches the limit

# --- SRH generation / trap-assisted leakage model ------------------------
Q = 1.602176634e-19
K_B = 8.617333262e-5
NI_300 = 9.65e15  # m^-3, intrinsic carrier density of Si at 300 K
A_J = 0.33e-12  # m^2, junction area incl. sidewall (0.12 um^2 + 1.42 um x 0.15 um)
W_0 = 0.05e-6  # m, zero-bias depletion width
V_BI = 0.9  # V, built-in potential
TAU_G_MEDIAN = 1e-6  # s, generation lifetime (median); short, as in an implant-damaged n+ junction
TAU_G_SIGMA_LN = 0.7
P_TAIL = 1e-3  # fraction of cells with trap-assisted leakage (assumed)
GAMMA_MEDIAN = 300.0  # field-enhancement factor of tail cells (median)
GAMMA_SIGMA_LN = 1.2

# Noise budget besides sense-amplifier mismatch (bitline-capacitance imbalance
# and coupling), after the 10 mV + 9 mV terms of the 16 Mb breakdown quoted
# by Al-Ars (2005).
NOISE_BUDGET_V = 0.019

REFRESH_WINDOWS_MS = (64.0, 32.0)


def _sizes() -> tuple[int, int]:
    return (200, 50) if os.environ.get("QUICK") else (2000, 500)


def ni_ratio(temp_c: float) -> float:
    """n_i(T) / n_i(300 K) with the Varshni band gap of silicon."""

    def ni(t_k: float) -> float:
        eg = 1.170 - 4.73e-4 * t_k**2 / (t_k + 636.0)
        return t_k**1.5 * math.exp(-eg / (2 * K_B * t_k))

    return ni(temp_c + 273.15) / ni(300.0)


def draw_cells(n_main: int, n_tail: int, seed: int = SEED) -> dict[str, np.ndarray]:
    """Per-cell generation-current prefactors (A at 300 K) and population labels."""
    rng = np.random.default_rng(seed)
    n = n_main + n_tail
    tau = TAU_G_MEDIAN * np.exp(TAU_G_SIGMA_LN * rng.standard_normal(n))
    gamma = np.ones(n)
    gamma[n_main:] = GAMMA_MEDIAN * np.exp(GAMMA_SIGMA_LN * rng.standard_normal(n_tail))
    k_gen = Q * NI_300 * A_J * W_0 / (2 * tau) * gamma
    tail = np.zeros(n, dtype=bool)
    tail[n_main:] = True
    weight = np.where(tail, P_TAIL / n_tail, (1 - P_TAIL) / n_main)
    return {"k_gen": k_gen, "tau": tau, "gamma": gamma, "tail": tail, "weight": weight}


def _leak_deck(k_gen: np.ndarray, temp_c: float, vbl: str = "{VBLP}") -> str:
    lines = [
        "* storage-node leakage of a cell population",
        ".include run.inc",
        ".include params.inc",
        f".param NIR={ni_ratio(temp_c):.6e}",
        "Vsn sn 0 0",
        f"Vbl bl 0 {vbl}",
        "Vwl wl 0 {VNWL}",
        "Vbb vbb 0 {VBB}",
    ]
    for k, kg in enumerate(k_gen):
        lines += [
            f"Vm{k} sn s{k} 0",
            f"XA{k} s{k} wl bl vbb sky130_fd_pr__nfet_g5v0d10v5 l={{LACC}} w={{WACC}}"
            " ad={WACC*0.29} pd={2*(WACC+0.29)} as={WACC*0.29} ps={2*(WACC+0.29)}",
            f"B{k} s{k} vbb I={{{kg:.6e}*NIR}}*sqrt((v(s{k},vbb)+{V_BI})/{V_BI})",
        ]
    lo, hi, step = V_SWEEP
    lines += [".control", f"dc Vsn {lo} {hi} {step}",
              "wrdata leak " + " ".join(f"i(Vm{k})" for k in range(len(k_gen))), ".endc", ".end"]
    return "\n".join(lines) + "\n"


def leakage_curves(k_gen: np.ndarray, temps: tuple[float, ...] = TEMPS,
                   vbl: str = "{VBLP}") -> tuple[np.ndarray, dict[float, np.ndarray]]:
    """Return the V grid and I_out[cell, V] (A, current leaving the node) per temperature.

    ``vbl`` is the bitline level during the retention interval: VBLP in
    standby, 0 V for the bitline-disturb case (another row on the same
    bitline open with '0' data).
    """
    chunks = [k_gen[i:i + CHUNK] for i in range(0, k_gen.size, CHUNK)]
    sims, keys = [], []
    for temp in temps:
        for j, part in enumerate(chunks):
            # Same seed at every temperature -> the same mismatch draw per cell.
            sims.append(Simulation("leak_mc.cir", deck_text=_leak_deck(part, temp, vbl), corner="tt_mm",
                                   temp_c=temp, seed=SEED + j, outputs=("leak",), gmin=GMIN))
            keys.append(temp)
    out: dict[float, list[np.ndarray]] = {t: [] for t in temps}
    v_grid = None
    for temp, res in zip(keys, run_many(sims)):
        data = np.array(read_wrdata(res.files["leak"]))
        v_grid = data[:, 0]
        out[temp].append(data[:, 1::2].T)
    return v_grid, {t: np.vstack(parts) for t, parts in out.items()}


def time_to_limit(v: np.ndarray, i_out: np.ndarray, v_start: float, v_stop: float,
                  cs: float = CS) -> float:
    """Integrate Cs dV / I from v_start to v_stop (either direction).

    ``i_out`` is the current leaving the node; the node moves down when it is
    positive. Returns ``T_CAP`` if the node stalls before reaching v_stop.
    """
    sign = -1.0 if v_stop < v_start else 1.0
    vv = np.linspace(v_start, v_stop, 400)
    drive = -sign * np.interp(vv, v, i_out)  # current pushing the node toward v_stop
    if np.any(drive <= 0):
        return T_CAP
    return float(min(np.trapezoid(cs / drive, sign * vv), T_CAP))


def sense_window() -> dict[str, float]:
    """Cell-voltage limits for a correct read of '1' and '0'."""
    cs_sum = json.loads((RESULTS / "charge_share_summary.json").read_text())
    sa = json.loads((RESULTS / "sa_offset_summary.json").read_text())
    meas = {r["measurement"]: float(r["value"]) for r in csv.DictReader(open(RESULTS / "full_cycle_meas.csv"))}
    a = CS / (CS + cs_sum["fitted_effective_cbl_ff"] * 1e-15)
    b = cs_sum["wl_coupling_offset_mv_mean"] * 1e-3
    limit = sa["sense_limit_mv"] * 1e-3 + NOISE_BUDGET_V
    return {
        "transfer_ratio": a,
        "coupling_offset_v": b,
        "required_signal_v": limit,
        "v_start1": meas["vsn_restore0"],
        "v_start0": meas["vsn_write1"],
        "v_min1": VBLP + (limit - b) / a,
        "v_max0": VBLP - (limit + b) / a,
    }


def _transient_check(win: dict[str, float]) -> dict[str, float]:
    """Direct long transient of the nominal cell at 85 C for both data states."""
    deck = "\n".join([
        "* nominal-cell retention transient",
        ".include run.inc",
        ".include params.inc",
        "Vbl bl 0 {VBLP}",
        "Vwl wl 0 {VNWL}",
        "Vbb vbb 0 {VBB}",
        f".param NIR={ni_ratio(85.0):.6e}",
        f".param KG={Q * NI_300 * A_J * W_0 / (2 * TAU_G_MEDIAN):.6e}",
        "XA1 s1 wl bl vbb sky130_fd_pr__nfet_g5v0d10v5 l={LACC} w={WACC}"
        " ad={WACC*0.29} pd={2*(WACC+0.29)} as={WACC*0.29} ps={2*(WACC+0.29)}",
        f"B1 s1 vbb I={{KG*NIR}}*sqrt((v(s1,vbb)+{V_BI})/{V_BI})",
        "C1 s1 0 {CS}",
        "XA0 s0 wl bl vbb sky130_fd_pr__nfet_g5v0d10v5 l={LACC} w={WACC}"
        " ad={WACC*0.29} pd={2*(WACC+0.29)} as={WACC*0.29} ps={2*(WACC+0.29)}",
        f"B0 s0 vbb I={{KG*NIR}}*sqrt((v(s0,vbb)+{V_BI})/{V_BI})",
        "C0 s0 0 {CS}",
        f".ic v(s1)={win['v_start1']} v(s0)={win['v_start0']}",
        ".tran 0.5m 2 uic",
        f".meas tran t1 WHEN v(s1)={win['v_min1']:.5f} FALL=1",
        f".meas tran t0 WHEN v(s0)={win['v_max0']:.5f} RISE=1",
        ".end",
    ]) + "\n"
    res = run(Simulation("ret_tran.cir", deck_text=deck, corner="tt", temp_c=85.0, gmin=GMIN))
    return {"t1_ms": res.meas.get("t1", float("nan")) * 1e3, "t0_ms": res.meas.get("t0", float("nan")) * 1e3}


def _nominal_curves() -> tuple[np.ndarray, dict[float, np.ndarray]]:
    """Leakage of the nominal (no-mismatch) cell, for the ODE-vs-transient check."""
    k_gen = np.array([Q * NI_300 * A_J * W_0 / (2 * TAU_G_MEDIAN)])
    sims = [Simulation("leak_nom.cir", deck_text=_leak_deck(k_gen, t), corner="tt", temp_c=t,
                       outputs=("leak",), gmin=GMIN) for t in TEMPS]
    curves = {}
    v = None
    for t, res in zip(TEMPS, run_many(sims)):
        d = np.array(read_wrdata(res.files["leak"]))
        v, curves[t] = d[:, 0], d[:, 1]
    return v, curves


def weighted_fail_fraction(t_ret: np.ndarray, weight: np.ndarray, window_s: float) -> float:
    return float(np.sum(weight[t_ret < window_s]) / np.sum(weight))


def main() -> None:
    n_main, n_tail = _sizes()
    cells = draw_cells(n_main, n_tail)
    win = sense_window()
    v, curves = leakage_curves(cells["k_gen"])
    n = cells["k_gen"].size

    t1 = {t: np.array([time_to_limit(v, curves[t][k], win["v_start1"], win["v_min1"]) for k in range(n)])
          for t in TEMPS}
    t0 = {t: np.array([time_to_limit(v, curves[t][k], win["v_start0"], win["v_max0"]) for k in range(n)])
          for t in TEMPS}
    t_ret = {t: np.minimum(t1[t], t0[t]) for t in TEMPS}

    # Bitline disturb at 85 C: the '1' cell sees VGS = VNWL with the full
    # cell voltage across the channel, so its subthreshold current (and the
    # access-device mismatch) now matters.
    _, dist = leakage_curves(cells["k_gen"], temps=(85.0,), vbl="0")
    t1_dist = np.array([time_to_limit(v, dist[85.0][k], win["v_start1"], win["v_min1"]) for k in range(n)])

    # nominal cell: ODE on its leakage curve vs direct transient
    v_nom, nom = _nominal_curves()
    ode = {"t1_ms": time_to_limit(v_nom, nom[85.0], win["v_start1"], win["v_min1"]) * 1e3,
           "t0_ms": time_to_limit(v_nom, nom[85.0], win["v_start0"], win["v_max0"]) * 1e3}
    tran = _transient_check(win)

    with open(RESULTS / "retention_mc.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["temp_c", "retention_ms"])
        for t in TEMPS:
            wr.writerows([[f"{t:g}", f"{x * 1e3:.4f}"] for x in t_ret[t]])
    with open(RESULTS / "retention_mc_cells.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["cell_id", "population", "weight", "tau_g_s", "gamma", "temp_c",
                     "t_store1_ms", "t_store0_ms", "retention_ms"])
        for t in TEMPS:
            for k in range(n):
                wr.writerow([k, "tail" if cells["tail"][k] else "main", f"{cells['weight'][k]:.6e}",
                             f"{cells['tau'][k]:.4e}", f"{cells['gamma'][k]:.4g}", f"{t:g}",
                             f"{t1[t][k] * 1e3:.4f}", f"{t0[t][k] * 1e3:.4f}", f"{t_ret[t][k] * 1e3:.4f}"])

    main_mask = ~cells["tail"]
    w = cells["weight"]
    per_temp = {}
    for t in TEMPS:
        per_temp[f"{t:g}"] = {
            "main_median_ms": float(np.median(t_ret[t][main_mask]) * 1e3),
            "main_min_ms": float(np.min(t_ret[t][main_mask]) * 1e3),
            "tail_median_ms": float(np.median(t_ret[t][cells["tail"]]) * 1e3),
            "store1_limited_fraction": float(np.mean(t1[t] <= t0[t])),
            **{f"fail_fraction_{int(wnd)}ms": weighted_fail_fraction(t_ret[t], w, wnd * 1e-3)
               for wnd in REFRESH_WINDOWS_MS},
        }
    med = np.array([np.median(t_ret[t][main_mask]) for t in TEMPS])
    tail_med = np.array([np.median(t_ret[t][cells["tail"]]) for t in TEMPS])
    inv_kt = 1 / (K_B * (np.array(TEMPS) + 273.15))
    ea_main = float(np.polyfit(inv_kt, np.log(med), 1)[0])
    ea_tail = float(np.polyfit(inv_kt, np.log(tail_med), 1)[0])
    summary = {
        "cells_main": n_main,
        "cells_tail": n_tail,
        "p_tail_assumed": P_TAIL,
        "sense_window": win,
        "per_temperature": per_temp,
        "activation_energy_main_ev": ea_main,
        "activation_energy_tail_ev": ea_tail,
        "main_median_ratio_85_to_95": float(med[TEMPS.index(85.0)] / med[TEMPS.index(95.0)]),
        "tail_median_ratio_85_to_95": float(tail_med[TEMPS.index(85.0)] / tail_med[TEMPS.index(95.0)]),
        "bitline_disturb_85c": {
            "main_median_ms": float(np.median(t1_dist[main_mask]) * 1e3),
            "main_p01_ms": float(np.percentile(t1_dist[main_mask], 1) * 1e3),
            "main_min_ms": float(np.min(t1_dist[main_mask]) * 1e3),
            "fail_fraction_64ms": weighted_fail_fraction(t1_dist, w, 0.064),
            "sigma_ln_main": float(np.std(np.log(t1_dist[main_mask]))),
            "sigma_ln_main_standby": float(np.std(np.log(t_ret[85.0][main_mask]))),
        },
        "nominal_cell_85c_ode_ms": ode,
        "nominal_cell_85c_transient_ms": tran,
    }
    (RESULTS / "retention_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    _plot(v_nom, nom, t_ret, t1_dist, cells, summary)
    print(json.dumps(summary, indent=2))


def _plot(v_nom, nom, t_ret, t1_dist, cells, summary) -> None:
    plotstyle.apply()
    import matplotlib.pyplot as plt

    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(15, 4.2))
    c = plotstyle.SERIES
    temps = np.array(TEMPS)
    inv = 1000 / (temps + 273.15)
    i1 = [np.interp(1.2, v_nom, nom[t]) for t in TEMPS]
    i0 = [-np.interp(0.0, v_nom, nom[t]) for t in TEMPS]  # net inflow of a '0' at 0 V
    tail_gen = [Q * NI_300 * A_J * W_0 / (2 * TAU_G_MEDIAN) * GAMMA_MEDIAN * ni_ratio(t)
                * math.sqrt((1.2 + V_BI) / V_BI) for t in TEMPS]
    a1.semilogy(inv, i1, "o-", color=c[0], label="nominal cell, stored '1' (V$_{SN}$ = 1.2 V)")
    a1.semilogy(inv, i0, "s-", color=c[1], label="nominal cell, stored '0': subthreshold inflow (V$_{SN}$ = 0 V)")
    a1.semilogy(inv, tail_gen, "^--", color=c[2], label="median tail cell: trap-assisted term")
    for t, x in zip(TEMPS, inv):
        a1.text(x, 4e-12, f"{t:.0f}°C", ha="center", fontsize=7, color=plotstyle.INK_2)
    a1.set_xlabel("1000 / T (1/K)")
    a1.set_ylabel("storage-node leakage (A)")
    a1.set_title("Leakage vs temperature")
    a1.text(0.03, 0.04, f"retention Ea: main {summary['activation_energy_main_ev']:.2f} eV, "
            f"tail {summary['activation_energy_tail_ev']:.2f} eV", transform=a1.transAxes,
            fontsize=7.5, color=plotstyle.INK_2)
    a1.set_ylim(1e-18, 1e-11)
    a1.legend(fontsize=7, loc="lower left", bbox_to_anchor=(0.0, 0.07))

    w = cells["weight"]
    for k, t in enumerate(TEMPS):
        order = np.argsort(t_ret[t])
        cdf = np.cumsum(w[order]) / np.sum(w)
        a2.loglog(t_ret[t][order] * 1e3, cdf, color=c[k], lw=1.6, label=f"{t:.0f} °C")
    for wnd in REFRESH_WINDOWS_MS:
        a2.axvline(wnd, color=plotstyle.INK_2, lw=0.8, ls="--")
        a2.text(wnd * 0.93, 2e-6, f"{wnd:.0f} ms", rotation=90, ha="right", fontsize=7.5, color=plotstyle.INK_2)
    a2.set_xlabel("retention time to the sensing limit (ms)")
    a2.set_ylabel("cumulative fraction of cells failing")
    a2.set_title("Retention distribution (Monte Carlo)")
    a2.set_ylim(1e-6, 1.2)
    a2.set_xlim(1, 1e6)
    a2.legend(fontsize=7.5, loc="lower right", title="temperature", title_fontsize=7.5)

    for k, (data, label) in enumerate(((t_ret[85.0], "standby (BL at VBLP)"),
                                      (t1_dist, "bitline disturb (BL at 0 V)"))):
        order = np.argsort(data)
        cdf = np.cumsum(w[order]) / np.sum(w)
        a3.loglog(data[order] * 1e3, cdf, color=c[[3, 7][k]], lw=1.6, label=label)
    a3.axvline(64, color=plotstyle.INK_2, lw=0.8, ls="--")
    a3.set_xlabel("retention time at 85 °C (ms)")
    a3.set_ylabel("cumulative fraction of cells failing")
    a3.set_title("85 °C: standby vs bitline disturb")
    a3.set_ylim(1e-6, 1.2)
    a3.legend(fontsize=7.5, loc="lower right")
    plotstyle.save(fig, FIGURES / "retention.png")


if __name__ == "__main__":
    main()
