"""Fault primitives (one or two cells) and the physical defects that expand into them.

Functional fault models follow van de Goor's taxonomy: stuck-at (SAF), transition (TF),
inversion / idempotent / state coupling (CFin, CFid, CFst) and address-decoder faults (AF).
DRAM-specific primitives add wired-AND bridges (wordline or bitline shorts), weak retention
cells and row-hammer-susceptible cells.

A physical defect (an open wordline, a dead sense amplifier, a particle) is a list of
primitives. Primitives are evaluated independently, which keeps the simulation exact for the
faults modelled here (no linked faults) and lets results be memoised per primitive class.

Cells are physical (row, col) pairs. Each primitive has "roles": role 0 is the victim (the
cell whose read is checked first), role 1 the aggressor or bridged partner where one exists.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .geometry import Geometry

Cell = tuple[int, int]


@dataclass(frozen=True)
class Primitive:
    """Base class. `cells` holds the physical cells in role order."""

    cells: tuple[Cell, ...]

    kind = "fault-free"

    def params(self) -> tuple:
        """Behaviour parameters that, with backgrounds and order, fully determine the result."""
        return ()

    # Hooks called by the march engine. `st` maps role index -> stored logical value.
    def on_write(self, st: list[int], role: int, value: int) -> None:
        st[role] = value

    def on_read(self, st: list[int], role: int) -> int:
        return st[role]

    def on_pause(self, st: list[int], ms: float, temp_c: float, geo: Geometry) -> None:
        pass

    def on_hammer(self, st: list[int], victim_dose: int, geo: Geometry) -> None:
        pass

    def access_role(self, addr_role: int) -> int:
        """Which stored cell an access to the address of `addr_role` reaches."""
        return addr_role


@dataclass(frozen=True)
class StuckAt(Primitive):
    value: int = 0
    kind = "SAF"

    def params(self):
        return (self.value,)

    def on_write(self, st, role, value):
        st[role] = self.value

    def on_read(self, st, role):
        return self.value


@dataclass(frozen=True)
class Transition(Primitive):
    rising: bool = True  # True: cell cannot go 0 -> 1; False: cannot go 1 -> 0
    kind = "TF"

    def params(self):
        return (self.rising,)

    def on_write(self, st, role, value):
        if self.rising and st[role] == 0 and value == 1:
            return
        if not self.rising and st[role] == 1 and value == 0:
            return
        st[role] = value


@dataclass(frozen=True)
class CouplingInversion(Primitive):
    """A transition of the aggressor (role 1) in the given direction inverts the victim."""

    rising: bool = True
    kind = "CFin"

    def params(self):
        return (self.rising,)

    def on_write(self, st, role, value):
        old = st[role]
        st[role] = value
        if role == 1 and old != value and (value == 1) == self.rising:
            st[0] ^= 1


@dataclass(frozen=True)
class CouplingIdempotent(Primitive):
    """A transition of the aggressor in the given direction forces the victim to `forced`."""

    rising: bool = True
    forced: int = 0
    kind = "CFid"

    def params(self):
        return (self.rising, self.forced)

    def on_write(self, st, role, value):
        old = st[role]
        st[role] = value
        if role == 1 and old != value and (value == 1) == self.rising:
            st[0] = self.forced


@dataclass(frozen=True)
class CouplingState(Primitive):
    """While the aggressor holds `state`, the victim is forced to `forced`."""

    state: int = 0
    forced: int = 0
    kind = "CFst"

    def params(self):
        return (self.state, self.forced)

    def _apply(self, st):
        if st[1] == self.state:
            st[0] = self.forced

    def on_write(self, st, role, value):
        st[role] = value
        self._apply(st)

    def on_read(self, st, role):
        self._apply(st)
        return st[role]


@dataclass(frozen=True)
class AddressAlias(Primitive):
    """Decoder fault: the address of role 0 selects the cell of role 1 instead of its own.

    Role 0's cell becomes unreachable and role 1's cell is reached by two addresses, the
    combination van de Goor calls AF types B and D.
    """

    kind = "AF"

    def access_role(self, addr_role):
        return 1


@dataclass(frozen=True)
class Bridge(Primitive):
    """Wired-AND short between two cells' storage paths (WL-WL or BL-BL short).

    Reading either cell returns the AND of the two; writes land normally. It is only
    visible when the two cells hold different data, so it depends on the data background.
    """

    kind = "BRIDGE"

    def on_read(self, st, role):
        return st[0] & st[1]


@dataclass(frozen=True)
class WeakRetention(Primitive):
    """A cell whose stored charge leaks away faster than its neighbours'.

    `t85_ms` is its retention time at 85 C; other temperatures scale with `accel_per_10c`.
    Leakage only discharges, so the cell fails only while it holds the charged value.
    """

    t85_ms: float = 100.0
    accel_per_10c: float = 2.0
    # Variable retention time (VRT): the cell switches between a leaky and a normal state.
    # `test_factor` is how much longer it holds charge in the state it happens to be in
    # while on the tester (1.0 = the leaky, worst-case state).
    test_factor: float = 1.0
    kind = "RET"

    def retention_ms(self, temp_c: float, factor: float = 1.0) -> float:
        return factor * self.t85_ms * self.accel_per_10c ** ((85.0 - temp_c) / 10.0)

    def on_pause(self, st, ms, temp_c, geo):
        row = self.cells[0][0]
        if st[0] == geo.charged_value(row) and ms > self.retention_ms(temp_c, self.test_factor):
            st[0] ^= 1


@dataclass(frozen=True)
class HammerVictim(Primitive):
    """A cell that flips once its physical neighbour rows see `threshold` activations
    within one refresh window (sum over both neighbours)."""

    threshold: int = 50_000
    kind = "RH"

    def on_hammer(self, st, victim_dose, geo):
        row = self.cells[0][0]
        if victim_dose >= self.threshold and st[0] == geo.charged_value(row):
            st[0] ^= 1


# ---- physical defects ------------------------------------------------------------------

@dataclass
class Defect:
    """A physical defect on one die: its root-cause label and the primitives it produces."""

    cause: str
    primitives: list[Primitive] = field(default_factory=list)
    # Where it is, for the EFA ground truth: subarray(s), row(s), column(s).
    location: dict = field(default_factory=dict)


# Root-cause labels used for ground truth and by the signature classifier.
CAUSES = (
    "single_cell",      # point defect in one cell: SAF or TF
    "coupling",         # leakage path between neighbouring cells
    "weak_retention",   # leaky storage node (junction, GIDL, capacitor dielectric)
    "row_hammer",       # cell susceptible to disturb from neighbour activations
    "wl_open",          # broken local wordline: cells beyond the break never connect
    "wl_short",         # two adjacent wordlines shorted
    "bl_short",         # two adjacent bitlines shorted
    "sense_amp",        # dead sense amplifier: one column in both subarrays of its stripe
    "row_decoder",      # row address bit stuck in a decoder: row aliasing
    "particle",         # particle / pattern defect: cluster of dead cells
)
