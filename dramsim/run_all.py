"""Reproduce every Part 2 table and figure.

    python -m dramsim.run_all             # full run (10,000 dies)
    python -m dramsim.run_all --quick     # 1,500 dies, for CI

Outputs go to results/ (CSV/JSON) and docs/figures/ (PNG).
"""

from __future__ import annotations

import argparse
import csv
import json
import pickle
import random
import time
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from . import algorithms as A  # noqa: E402
from . import faults as F  # noqa: E402
from .bitmap import run_die  # noqa: E402
from .die import Die, DieParams, _hard_defect  # noqa: E402
from .efa import classify  # noqa: E402
from .engine import guaranteed_detect  # noqa: E402
from .flow import evaluate, greedy_flow, simulate_lot  # noqa: E402
from .geometry import Geometry  # noqa: E402
from .repair import Spares  # noqa: E402
from .retention import load as load_retention  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = ROOT / "docs" / "figures"
BUILD = ROOT / "build"

INK, MUTED, GRID = "#1f2328", "#6b7280", "#e5e7eb"
PALETTE = ["#2563eb", "#dc2626", "#059669", "#d97706", "#7c3aed", "#0891b2",
           "#db2777", "#65a30d", "#111827", "#9ca3af"]
plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150, "font.size": 9, "axes.edgecolor": MUTED,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
})


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.close(fig)


# ---- 1. march-test coverage vs theory ------------------------------------------------------

THEORY = {   # van de Goor: guaranteed detection of unlinked faults (True = 100 %)
    "MATS+": {"SAF": True, "AF": True, "TF": False, "CFin": False, "CFid": False, "CFst": False},
    "March C-": {k: True for k in ("SAF", "AF", "TF", "CFin", "CFid", "CFst")},
    "March SS": {k: True for k in ("SAF", "AF", "TF", "CFin", "CFid", "CFst")},
}


def coverage(geo: Geometry, n: int = 60, seed: int = 3):
    rnd = random.Random(seed)

    def one():
        return rnd.randrange(geo.rows), rnd.randrange(geo.cols)

    def two():
        r, c = rnd.randrange(geo.rows), rnd.randrange(geo.cols - 1)
        if rnd.random() < 0.5:   # same row, next column
            cells = ((r, c), (r, c + 1))
        else:                    # physical neighbour row, same column
            nb = geo.phys_neighbours(r)
            cells = ((r, c), (rnd.choice(nb), c))
        return cells if rnd.random() < 0.5 else cells[::-1]

    fam = {
        "SAF": [F.StuckAt((one(),), v) for v in (0, 1) for _ in range(n // 2)],
        "TF": [F.Transition((one(),), u) for u in (True, False) for _ in range(n // 2)],
        "CFin": [F.CouplingInversion(two(), u) for u in (True, False) for _ in range(n // 2)],
        "CFid": [F.CouplingIdempotent(two(), u, v) for u in (True, False) for v in (0, 1)
                 for _ in range(n // 4)],
        "CFst": [F.CouplingState(two(), s, v) for s in (0, 1) for v in (0, 1) for _ in range(n // 4)],
        "AF": [F.AddressAlias(two()) for _ in range(n)],
        "Bridge": [F.Bridge(two()) for _ in range(n)],
    }
    tests = [A.march("MATS+", A.MATS_PLUS), A.march("March C-", A.MARCH_C_MINUS),
             A.march("March SS", A.MARCH_SS), A.march("Scan", A.SCAN, "solid"),
             A.march("Scan", A.SCAN, "checker")]
    table = {t.name: {k: 100.0 * sum(guaranteed_detect(p, t, geo) for p in ps) / len(ps)
                      for k, ps in fam.items()} for t in tests}
    mism = []
    for alg, exp in THEORY.items():
        got = table[f"{alg} [solid]"]
        for k, full in exp.items():
            if full != (got[k] == 100.0):
                mism.append(f"{alg}/{k}: theory {'100%' if full else '<100%'}, simulated {got[k]:.0f}%")

    with open(RES / "coverage.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["test", "length_N"] + list(fam))
        for t in tests:
            w.writerow([t.name, t.ops_per_cell] + [f"{table[t.name][k]:.1f}" for k in fam])

    fig, ax = plt.subplots(figsize=(6.6, 2.9))
    m = np.array([[table[t.name][k] for k in fam] for t in tests])
    ax.imshow(m, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    ax.grid(False)
    ax.set_xticks(range(len(fam)), list(fam))
    ax.set_yticks(range(len(tests)), [f"{t.name} ({t.ops_per_cell}N)" for t in tests])
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            ax.text(j, i, f"{m[i, j]:.0f}", ha="center", va="center",
                    color="white" if m[i, j] > 60 else INK, fontsize=8)
    ax.set_title("Guaranteed fault coverage (%) by fault-model family", loc="left", color=INK)
    save(fig, "coverage.png")
    return table, mism


# ---- 2. fail bit map of a showcase die -------------------------------------------------

def showcase(geo: Geometry, tests):
    rng = random.Random(11)
    defects = []
    for cause in ("wl_open", "wl_short", "bl_short", "sense_amp", "row_decoder", "particle",
                  "particle", "single_cell", "single_cell", "coupling"):
        defects.append(_hard_defect(cause, geo, rng))
    params = DieParams()
    for t in params.retention.sample_tail(rng, 40):
        r, c = rng.randrange(geo.rows), rng.randrange(geo.cols)
        defects.append(F.Defect("weak_retention", [F.WeakRetention(((r, c),), t)], {}))
    for _ in range(25):
        r, c = rng.randrange(geo.rows), rng.randrange(geo.cols)
        defects.append(F.Defect("row_hammer", [F.HammerVictim(((r, c),), int(rng.uniform(20e3, 60e3)))], {}))
    die = Die(0, defects)
    res = run_die(die, tests, geo)
    sigs = classify(res.fails, tests, geo)

    fig, ax = plt.subplots(figsize=(7.2, 6.4))
    causes = sorted({s.cause for s in sigs})
    for i, cause in enumerate(causes):
        pts = [c for s in sigs if s.cause == cause for c in s.cells]
        ys, xs = zip(*pts)
        bits = cause in ("weak_retention", "row_hammer", "single_cell", "coupling")
        size = 9 if bits else (6 if cause == "particle" else 1.5)
        ax.scatter(xs, ys, s=size, color=PALETTE[i % len(PALETTE)], linewidths=0,
                   label=f"{cause} ({sum(1 for s in sigs if s.cause == cause)})")
    for s in range(1, geo.subarrays):
        ax.axhline(s * geo.rows_per_sa, color=GRID, lw=0.6, zorder=0)
    ax.set_xlim(0, geo.cols)
    ax.set_ylim(geo.rows, 0)
    ax.grid(False)
    ax.set_xlabel("physical column")
    ax.set_ylabel("physical row (lines = subarray / sense-amp stripe boundaries)")
    ax.set_title("Fail bit map of one die, classified by signature", loc="left", color=INK)
    leg = ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8)
    for h in leg.legend_handles:
        h.set_sizes([24])
    save(fig, "failmap_showcase.png")
    return [{"shape": s.shape, "cause": s.cause, "cells": len(s.cells), "detail": s.detail}
            for s in sigs if s.shape not in ("single", "pair")]


# ---- 3. EFA classification accuracy -----------------------------------------------------

def efa_accuracy(lot, tests, geo, n=2000):
    conf: Counter = Counter()
    for d in lot[:n]:
        fails: dict = {}
        for df in d.found:
            for ti, cells in df.items():
                for c in cells:
                    fails.setdefault(c, set()).add(ti)
        owner = {}
        for s in classify(fails, tests, geo):
            for c in s.cells:
                owner[c] = s.cause
        for cause, df in zip(d.causes, d.found):
            cells = set().union(*df.values()) if df else set()
            if cells:
                conf[(cause, Counter(owner[c] for c in cells).most_common(1)[0][0])] += 1
    labels = list(F.CAUSES)
    m = np.array([[conf[(a, b)] for b in labels] for a in labels], float)
    rows = m.sum(1, keepdims=True)
    pct = np.divide(m, rows, out=np.zeros_like(m), where=rows > 0) * 100
    acc = {a: (pct[i, i], int(rows[i, 0])) for i, a in enumerate(labels)}
    hard = [a for a in labels if a not in ("weak_retention", "row_hammer")]
    overall = sum(m[i, i] for i in range(len(labels))) / m.sum() * 100
    hard_acc = sum(m[labels.index(a), labels.index(a)] for a in hard) / \
        sum(m[labels.index(a)].sum() for a in hard) * 100

    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
    ax.grid(False)
    ax.set_xticks(range(len(labels)), labels, rotation=40, ha="right")
    ax.set_yticks(range(len(labels)), [f"{a} (n={int(rows[i, 0])})" for i, a in enumerate(labels)])
    for i in range(len(labels)):
        for j in range(len(labels)):
            if pct[i, j] >= 0.5:
                ax.text(j, i, f"{pct[i, j]:.0f}", ha="center", va="center", fontsize=7,
                        color="white" if pct[i, j] > 60 else INK)
    ax.set_xlabel("root cause assigned from the fail bit map")
    ax.set_ylabel("injected root cause")
    ax.set_title("Signature classification vs ground truth (% of detected defects)", loc="left", color=INK)
    save(fig, "efa_confusion.png")
    return acc, overall, hard_acc


# ---- 4. repair: yield vs defect density ---------------------------------------------------

def repair_curves(geo, quick):
    tests = [A.march("March C-", A.MARCH_C_MINUS), A.retention(256, 85.0)]
    dens = [1, 2, 4, 8, 12, 16]
    n = 150 if quick else 600
    configs = [Spares(0, 0), Spares(2, 2), Spares(4, 4), Spares(8, 4)]
    out = {}
    for dd in dens:
        p = DieParams(hard_defects_mean=dd)
        lot = simulate_lot(n, geo, tests, p, seed=100 + dd)
        for sp in configs:
            for method in ("exact", "greedy") if sp == Spares(4, 4) else ("exact",):
                r = evaluate(lot, (0, 1), tests, geo, sp, method)
                out[(dd, sp.rows, sp.cols, method)] = r.yield_pct

    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for i, sp in enumerate(configs):
        ys = [out[(d, sp.rows, sp.cols, "exact")] for d in dens]
        ax.plot(dens, ys, "o-", color=PALETTE[i], ms=3.5, label=("no redundancy" if sp == Spares(0, 0)
                                                       else f"{sp.rows} rows + {sp.cols} cols per subarray"))
    ys = [out[(d, 4, 4, "greedy")] for d in dens]
    ax.plot(dens, ys, "x", color=MUTED, ms=5, label="4 + 4, greedy allocation")
    ax.set_xlabel("mean hard defects per bank")
    ax.set_ylabel("dies shipped after repair (%)")
    ax.set_ylim(0, 102)
    ax.set_title("Redundancy repair: yield vs defect density", loc="left", color=INK)
    ax.legend(fontsize=8)
    save(fig, "repair_yield.png")
    with open(RES / "repair_yield.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["defects_per_bank", "spare_rows", "spare_cols", "method", "yield_pct"])
        for (d, r, c, m), y in sorted(out.items()):
            w.writerow([d, r, c, m, f"{y:.2f}"])
    return out


# ---- 5. test flows -------------------------------------------------------------------------

def flows(lot, tests, geo):
    idx = {t.name: i for i, t in enumerate(tests)}

    def f(*names):
        return tuple(idx[n] for n in names)

    named = {
        "MATS+ only": f("MATS+ [solid]"),
        "March C-": f("March C- [solid]"),
        "March C- + 64 ms retention @ 85 C": f("March C- [solid]", "Retention 64 ms @ 85 C"),
        "March C- + 256 ms retention @ 85 C": f("March C- [solid]", "Retention 256 ms @ 85 C"),
        "March C- + 1024 ms retention @ 25 C": f("March C- [solid]", "Retention 1024 ms @ 25 C"),
        "+ hammer 25k, logical neighbours": f("March C- [solid]", "Retention 256 ms @ 85 C",
                                              "Hammer 25k (logical)"),
        "+ hammer 25k, physical, 1/4 rows": f("March C- [solid]", "Retention 256 ms @ 85 C",
                                              "Hammer 25k (physical, 1/4 rows)"),
        "+ hammer 25k, physical neighbours": f("March C- [solid]", "Retention 256 ms @ 85 C",
                                               "Hammer 25k (physical)"),
        "Full catalogue": tuple(range(len(tests))),
    }
    table = {k: evaluate(lot, v, tests, geo) for k, v in named.items()}

    sweep = []
    for p in (64, 96, 128, 192, 256, 384, 512):
        r = evaluate(lot, f("March C- [solid]", f"Retention {p} ms @ 85 C", "Hammer 25k (physical)"),
                     tests, geo)
        sweep.append((p, r))

    path = greedy_flow(lot[:3000], tests, geo)   # subset: each step re-evaluates every test

    with open(RES / "flows.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["flow", "tests", "time_ms", "yield_pct", "escapes", "shipped", "dppm", "dppm_upper95"])
        for k, r in table.items():
            w.writerow([k, " + ".join(tests[i].name for i in r.tests), f"{r.time_ms:.1f}",
                        f"{r.yield_pct:.2f}", r.escapes, r.shipped, f"{r.dppm:.0f}", f"{r.dppm_upper95:.0f}"])

    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    for i, (k, r) in enumerate(table.items()):
        y = max(r.dppm, 1.0)
        ax.scatter(r.time_ms, y, s=22, color=PALETTE[i % len(PALETTE)], zorder=3,
                   label=k + (f"  (0 escapes, 95% bound {r.dppm_upper95:.0f})" if r.escapes == 0 else ""))
    gx = [max(r.time_ms, 0.5) for r in path]
    gy = [max(r.dppm, 1.0) for r in path]
    ax.step(gx, gy, where="post", color=MUTED, lw=0.8, ls=":", label="greedy flow (DPPM per ms)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("tester time per bank (ms, log)")
    ax.set_ylabel("escapes (DPPM, log; 0 plotted at 1)")
    ax.set_title("Test-flow trade-off: tester time vs field escapes", loc="left", color=INK)
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=7.5)
    save(fig, "flow_pareto.png")

    fig, ax1 = plt.subplots(figsize=(6.4, 3.4))
    ps = [p for p, _ in sweep]
    ax1.plot(ps, [max(r.dppm, 1) for _, r in sweep], "o-", color=PALETTE[1], ms=3.5, label="escapes (DPPM)")
    ax1.set_yscale("log")
    ax1.set_xlabel("retention test pause at 85 C (ms); field refresh window is 64 ms")
    ax1.set_ylabel("escapes (DPPM, log)", color=PALETTE[1])
    ax2 = ax1.twinx()
    ax2.plot(ps, [r.yield_pct for _, r in sweep], "s--", color=PALETTE[0], ms=3, label="yield")
    ax2.set_ylabel("yield after repair (%)", color=PALETTE[0])
    ax2.grid(False)
    ax2.spines["right"].set_visible(True)
    ax1.set_title("Retention guardband: escapes vs yield", loc="left", color=INK)
    save(fig, "retention_guardband.png")

    return table, sweep, path


# ---- main ----------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dies", type=int, default=10_000)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    n = 1500 if a.quick else a.dies
    RES.mkdir(exist_ok=True)
    BUILD.mkdir(exist_ok=True)
    geo = Geometry()
    ret = load_retention()
    params = DieParams(retention=ret)
    tests = A.standard_catalogue()
    t0 = time.time()

    cov, mism = coverage(geo)
    print(f"[coverage] theory mismatches: {len(mism)}", *mism, sep="\n  ")
    sigs = showcase(geo, tests)
    print(f"[showcase] {len(sigs)} line/cluster signatures")

    cache = BUILD / f"lot_{n}.pkl"
    if cache.exists():
        lot = pickle.loads(cache.read_bytes())
    else:
        lot = simulate_lot(n, geo, tests, params)
        cache.write_bytes(pickle.dumps(lot))
    print(f"[lot] {n} dies in {time.time() - t0:.0f} s")

    acc, overall, hard_acc = efa_accuracy(lot, tests, geo, n=min(n, 2000))
    print(f"[efa] overall {overall:.1f}%, hard defects {hard_acc:.1f}%")
    rep = repair_curves(geo, a.quick)
    table, sweep, path = flows(lot, tests, geo)
    for k, r in table.items():
        print(f"  {k:40s} {r.time_ms:9.1f} ms  yield {r.yield_pct:5.1f}%  DPPM {r.dppm:8.0f} (95% ub {r.dppm_upper95:.0f})")

    summary = {
        "dies": n,
        "geometry": {"subarrays": geo.subarrays, "rows_per_subarray": geo.rows_per_sa,
                     "cols": geo.cols, "bits": geo.cells},
        "retention_model": {"source": ret.source, "accel_per_10c": round(ret.accel_per_10c, 3)},
        "coverage_theory_mismatches": mism,
        "coverage": cov,
        "efa_accuracy_pct": {k: round(v[0], 1) for k, v in acc.items()},
        "efa_counts": {k: v[1] for k, v in acc.items()},
        "efa_overall_pct": round(overall, 1),
        "efa_hard_defects_pct": round(hard_acc, 1),
        "repair_yield": {f"{d}/{r}+{c}/{m}": round(y, 2) for (d, r, c, m), y in rep.items()},
        "flows": {k: {"time_ms": round(r.time_ms, 1), "yield_pct": round(r.yield_pct, 2),
                      "escapes": r.escapes, "dppm": round(r.dppm), "dppm_upper95": round(r.dppm_upper95)}
                  for k, r in table.items()},
        "guardband": [{"pause_ms": p, "dppm": round(r.dppm), "yield_pct": round(r.yield_pct, 2)}
                      for p, r in sweep],
        "greedy_flow": [{"tests": [tests[i].name for i in r.tests], "time_ms": round(r.time_ms, 1),
                         "dppm": round(r.dppm)} for r in path],
        "showcase_signatures": sigs,
        "runtime_s": round(time.time() - t0),
    }
    (RES / "summary_array.json").write_text(json.dumps(summary, indent=2))
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
