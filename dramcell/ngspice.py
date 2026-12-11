"""Thin, dependency-free driver around batch-mode ngspice.

A simulation is a netlist from ``spice/netlists`` plus a parameter file that
is a copy of ``defaults.inc`` with selected ``.param`` lines rewritten. Each
run gets its own scratch directory so runs can execute in parallel.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
NETLISTS = REPO / "spice" / "netlists"
BUILD = REPO / "build"
LIBRARY = BUILD / "sky130_dram.lib"
RESULTS = REPO / "results"
FIGURES = REPO / "docs" / "figures"

_PARAM_LINE = re.compile(r"^\.param\s+(\w+)\s*=.*$", re.MULTILINE)
_MEAS_LINE = re.compile(r"^(\w+)\s+=\s+([-+0-9.eE]+)", re.MULTILINE)


class SpiceError(RuntimeError):
    """ngspice failed or a requested measurement is missing."""


def default_jobs() -> int:
    """Number of parallel ngspice processes (``JOBS`` env var or CPU count)."""
    return int(os.environ.get("JOBS", os.cpu_count() or 4))


def render_params(overrides: dict[str, object] | None = None) -> str:
    """Return ``defaults.inc`` with the given ``.param`` values substituted.

    Raises ``KeyError`` for a parameter that does not exist in the defaults,
    so a typo can never silently fall back to the nominal value.
    """
    text = (NETLISTS / "defaults.inc").read_text()
    known = set(_PARAM_LINE.findall(text))
    for name, value in (overrides or {}).items():
        if name not in known:
            raise KeyError(f"unknown parameter {name!r}")
        text = re.sub(
            rf"^\.param\s+{name}\s*=.*$", f".param {name}={value}", text, flags=re.MULTILINE
        )
    return text


@dataclass
class Simulation:
    """One ngspice batch run.

    ``deck`` is the file name of a netlist in ``spice/netlists`` or, when
    ``deck_text`` is given, the name under which that text is written.
    ``outputs`` lists files (written by ``wrdata``) to keep in the result.
    """

    deck: str
    params: dict[str, object] = field(default_factory=dict)
    corner: str = "tt"
    temp_c: float = 27.0
    seed: int | None = None
    deck_text: str | None = None
    outputs: tuple[str, ...] = ()
    gmin: float = 1e-15


@dataclass
class Result:
    meas: dict[str, float]
    files: dict[str, str]
    log: str

    def __getitem__(self, key: str) -> float:
        try:
            return self.meas[key]
        except KeyError as exc:
            raise SpiceError(f"measurement {key!r} missing\n{self.log[-2000:]}") from exc


def _run_inc(sim: Simulation) -> str:
    if not LIBRARY.exists():
        raise SpiceError(f"{LIBRARY} not found; run `make lib` first")
    lines = [
        f".lib {LIBRARY} {sim.corner}",
        f".temp {sim.temp_c}",
        # The default gmin (1e-12 S) shunts every junction and would add about
        # 1 pA of fictitious leakage -- larger than the real cell leakage.
        f".option gmin={sim.gmin}",
    ]
    if sim.seed is not None:
        lines.append(f".option seed={sim.seed}")
    return "\n".join(lines) + "\n"


def run(sim: Simulation, timeout: float = 3600.0) -> Result:
    """Run one simulation and return its ``.meas`` values and output files."""
    with tempfile.TemporaryDirectory(prefix="dramspice_") as tmp:
        work = Path(tmp)
        for name in ("column.sub",):
            shutil.copy(NETLISTS / name, work / name)
        (work / "run.inc").write_text(_run_inc(sim))
        (work / "params.inc").write_text(render_params(sim.params))
        deck = work / sim.deck
        deck.write_text(sim.deck_text if sim.deck_text is not None else (NETLISTS / sim.deck).read_text())
        proc = subprocess.run(
            ["ngspice", "-b", deck.name],
            cwd=work,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        log = proc.stdout + proc.stderr
        if proc.returncode != 0:
            raise SpiceError(f"ngspice exited with {proc.returncode}\n{log[-3000:]}")
        files = {}
        for name in sim.outputs:
            path = work / name
            if not path.exists():
                raise SpiceError(f"expected output {name} not written\n{log[-3000:]}")
            files[name] = path.read_text()
    meas = {m.group(1).lower(): float(m.group(2)) for m in _MEAS_LINE.finditer(log)}
    return Result(meas=meas, files=files, log=log)


def run_many(sims: list[Simulation], jobs: int | None = None) -> list[Result]:
    """Run simulations in parallel (one ngspice process per simulation)."""
    with ThreadPoolExecutor(max_workers=jobs or default_jobs()) as pool:
        return list(pool.map(run, sims))


def read_wrdata(text: str) -> list[list[float]]:
    """Parse an ngspice ``wrdata`` file into rows of floats.

    ``wrdata`` writes an (x, y) column pair per vector; callers pick the
    columns they need.
    """
    rows = []
    for line in text.splitlines():
        parts = line.split()
        if parts:
            rows.append([float(p) for p in parts])
    return rows
