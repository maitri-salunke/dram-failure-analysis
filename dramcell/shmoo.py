"""Shmoo plots (VDD vs tRCD) from the swept read-cycle simulations.

Reads ``results/shmoo_<corner>_<temp>.csv`` written by
``spice/scripts/shmoo.sh`` and draws pass/fail maps, with the minimum
passing tRCD per supply (the shmoo boundary) listed in a summary.

Outputs
  results/shmoo_summary.json
  docs/figures/shmoo.png
"""

from __future__ import annotations

import csv
import json

import numpy as np

from . import plotstyle
from .ngspice import FIGURES, RESULTS

CONDITIONS = [("tt", 25), ("ss", 85)]
LABELS = {("tt", 25): "typical corner, 25 °C", ("ss", 85): "slow-slow corner, 85 °C"}


def load(corner: str, temp: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with open(RESULTS / f"shmoo_{corner}_{temp}.csv") as fh:
        rows = list(csv.DictReader(fh))
    vdd = np.array(sorted({float(r["vdd_v"]) for r in rows}))
    trcd = np.array(sorted({float(r["trcd_ns"]) for r in rows}))
    grid = np.zeros((vdd.size, trcd.size), dtype=int)  # 0 fail both, 1 fail one, 2 pass
    p1 = np.zeros_like(grid)
    p0 = np.zeros_like(grid)
    for r in rows:
        i = int(np.searchsorted(vdd, float(r["vdd_v"])))
        j = int(np.searchsorted(trcd, float(r["trcd_ns"])))
        p1[i, j], p0[i, j] = int(r["pass_read1"]), int(r["pass_read0"])
        grid[i, j] = p1[i, j] + p0[i, j]
    return vdd, trcd, grid, p1, p0


def boundary(vdd: np.ndarray, trcd: np.ndarray, grid: np.ndarray) -> dict[str, float | None]:
    """Minimum tRCD from which every longer tRCD passes, per VDD (None if never)."""
    out = {}
    for i, v in enumerate(vdd):
        ok = grid[i] == 2
        first = None
        for j in range(trcd.size):
            if ok[j:].all():
                first = float(trcd[j])
                break
        out[f"{v:.2f}"] = first
    return out


def main() -> None:
    plotstyle.apply()
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    cmap = ListedColormap([plotstyle.CRITICAL, "#f2b8a2", plotstyle.GOOD])
    fig, axes = plt.subplots(1, len(CONDITIONS), figsize=(11, 4.3), sharey=True)
    summary = {}
    for ax, (corner, temp) in zip(axes, CONDITIONS):
        vdd, trcd, grid, p1, p0 = load(corner, temp)
        dv = np.diff(vdd).mean() if vdd.size > 1 else 0.1
        dt = np.diff(trcd).mean() if trcd.size > 1 else 1.0
        ax.imshow(grid, origin="lower", cmap=cmap, vmin=0, vmax=2, aspect="auto",
                  extent=(trcd[0] - dt / 2, trcd[-1] + dt / 2, vdd[0] - dv / 2, vdd[-1] + dv / 2),
                  interpolation="nearest")
        # mark which data value fails on the partial-fail cells
        for i in range(vdd.size):
            for j in range(trcd.size):
                if grid[i, j] == 1:
                    ax.text(trcd[j], vdd[i], "0" if p1[i, j] else "1", ha="center", va="center",
                            fontsize=6, color=plotstyle.INK)
        ax.axhline(1.8, color=plotstyle.INK, lw=0.8, ls="--")
        ax.set_xlabel("tRCD: wordline rise → column select (ns)")
        ax.set_title(LABELS[(corner, temp)])
        ax.grid(False)
        b = boundary(vdd, trcd, grid)
        summary[f"{corner}_{temp}C"] = {
            "points": int(grid.size),
            "pass": int((grid == 2).sum()),
            "min_trcd_ns_by_vdd": b,
            "min_trcd_ns_at_1v8": b.get("1.80"),
            "min_vdd_passing_at_trcd_max": float(vdd[np.argmax(grid[:, -1] == 2)]) if (grid[:, -1] == 2).any() else None,
        }
    axes[0].set_ylabel("array supply VDD (V)")
    axes[0].text(axes[0].get_xlim()[1] - 0.3, 1.81, "nominal", ha="right", va="bottom", fontsize=7.5)
    fig.legend(handles=[Patch(color=plotstyle.GOOD, label="pass ('1' and '0')"),
                        Patch(color="#f2b8a2", label="one data value fails (digit = failing value)"),
                        Patch(color=plotstyle.CRITICAL, label="both fail")],
               loc="lower center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("Shmoo: read pass/fail vs VDD and tRCD (SPICE, VPP = 3.3 V, sense enable 4 ns after WL)",
                 fontsize=10.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    plotstyle.save(fig, FIGURES / "shmoo.png")
    (RESULTS / "shmoo_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "min_trcd_ns_by_vdd"}
                      for k, v in summary.items()}, indent=2))


if __name__ == "__main__":
    main()
