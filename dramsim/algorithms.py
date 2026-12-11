"""Test algorithms: march tests, data backgrounds, retention pause tests and row-hammer tests.

A test is a sequence of elements. A march element visits every address in ascending
("up"), descending ("down") or either ("any") order and applies its operations to each
address before moving on. Two element types apply once to the whole array: a pause
(retention) and a hammer pass.

Data values are logical; the data background is XORed in by physical location, the way a
tester applies checkerboard or stripe patterns after descrambling addresses.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .geometry import Geometry

# Operations: ("w", d) write, ("r", d) read and expect d, ("p", ms) pause, ("h",) hammer.
Op = tuple


@dataclass(frozen=True)
class Element:
    order: str          # "up", "down", "any", "pause", "hammer"
    ops: tuple[Op, ...]


@dataclass(frozen=True)
class Timing:
    """Array timing used to cost a test (DDR4-3200-like values, one bank)."""

    t_rc_ns: float = 45.75      # ACT to ACT, same bank
    t_ccd_ns: float = 2.5       # column command spacing (BL8 at 3200 MT/s)
    burst_bits: int = 64        # x8 device, burst length 8


@dataclass(frozen=True)
class Test:
    name: str
    elements: tuple[Element, ...]
    background: str = "solid"   # solid, checker, rowstripe, colstripe, charged
    temp_c: float = 25.0
    hammer_count: int = 0       # activations per aggressor row per target
    hammer_adjacency: str = "physical"   # "physical" or "logical" (scramble ignored)
    hammer_stride: int = 1      # hammer every n-th target row (sampling)
    notes: str = field(default="", compare=False)

    @property
    def ops_per_cell(self) -> int:
        return sum(len(e.ops) for e in self.elements if e.order in ("up", "down", "any"))

    @property
    def pause_ms(self) -> float:
        return sum(op[1] for e in self.elements if e.order == "pause" for op in e.ops)

    def time_ms(self, geo: Geometry, timing: Timing = Timing()) -> float:
        """Tester time for one bank: row-by-row passes, pauses and hammering."""
        bursts_per_row = geo.cols / timing.burst_bits
        pass_ns = geo.rows * (timing.t_rc_ns + bursts_per_row * timing.t_ccd_ns)
        t = self.ops_per_cell * pass_ns / 1e6 + self.pause_ms
        if any(e.order == "hammer" for e in self.elements):
            targets = geo.rows / self.hammer_stride
            t += targets * 2 * self.hammer_count * timing.t_rc_ns / 1e6
        return t


def background_bit(bg: str, geo: Geometry, prow: int, col: int) -> int:
    if bg == "solid":
        return 0
    if bg == "checker":
        return (prow + col) & 1
    if bg == "rowstripe":
        return prow & 1
    if bg == "colstripe":
        return col & 1
    if bg == "charged":
        return geo.charged_value(prow)   # logical 0 written as "charged" everywhere
    raise ValueError(f"unknown background {bg!r}")


def _m(order: str, *ops: Op) -> Element:
    return Element(order, tuple(ops))


W0, W1, R0, R1 = ("w", 0), ("w", 1), ("r", 0), ("r", 1)

# Classic march tests (van de Goor). Lengths: MATS+ 5N, March C- 10N, March SS 22N.
MATS_PLUS = (_m("any", W0), _m("up", R0, W1), _m("down", R1, W0))
MARCH_C_MINUS = (
    _m("any", W0), _m("up", R0, W1), _m("up", R1, W0),
    _m("down", R0, W1), _m("down", R1, W0), _m("any", R0),
)
MARCH_SS = (
    _m("any", W0),
    _m("up", R0, R0, W0, R0, W1), _m("up", R1, R1, W1, R1, W0),
    _m("down", R0, R0, W0, R0, W1), _m("down", R1, R1, W1, R1, W0),
    _m("any", R0),
)
# Scan test with a pattern and its complement (4N): write, read, write inverse, read.
SCAN = (_m("any", W0), _m("any", R0), _m("any", W1), _m("any", R1))


def march(name: str, elements, background: str = "solid", temp_c: float = 25.0) -> Test:
    return Test(f"{name} [{background}]", tuple(elements), background, temp_c)


def retention(pause_ms: float, temp_c: float) -> Test:
    """Write every cell to its charged state, wait, read back."""
    els = (_m("any", W0), _m("pause", ("p", pause_ms)), _m("any", R0))
    return Test(f"Retention {pause_ms:g} ms @ {temp_c:g} C", els, "charged", temp_c)


def hammer(count: int, adjacency: str = "physical", stride: int = 1) -> Test:
    """Charge every cell, double-sided hammer around each target row, read back."""
    els = (_m("any", W0), _m("hammer", ("h",)), _m("any", R0))
    tag = "" if stride == 1 else f", 1/{stride} rows"
    return Test(f"Hammer {count // 1000}k ({adjacency}{tag})", els, "charged", 25.0,
                hammer_count=count, hammer_adjacency=adjacency, hammer_stride=stride)


def standard_catalogue() -> list[Test]:
    """Candidate tests for the flow optimisation."""
    cat = [
        march("MATS+", MATS_PLUS),
        march("March C-", MARCH_C_MINUS),
        march("March C-", MARCH_C_MINUS, "checker"),
        march("March C-", MARCH_C_MINUS, "rowstripe"),
        march("March C-", MARCH_C_MINUS, "colstripe"),
        march("March SS", MARCH_SS),
        march("Scan", SCAN, "checker"),
        march("Scan", SCAN, "colstripe"),
        march("Scan", SCAN, "rowstripe"),
    ]
    cat += [retention(p, 85.0) for p in (64, 96, 128, 192, 256, 384, 512)]
    cat += [retention(1024, 25.0)]
    cat += [hammer(25_000, "logical"), hammer(25_000, "physical"),
            hammer(25_000, "physical", stride=4)]
    return cat
