"""Electrical failure analysis: classify fail-bit-map signatures and assign likely root causes.

Product engineers read a fail bit map in two dimensions: its shape in the physical array
(single bit, row, column, cluster, and how lines line up with the subarray and sense-amp
stripe boundaries) and which tests and conditions make the bits fail (every pattern, only
some march sequences, only after a hot pause, only after hammering). This module encodes
that reasoning as rules and returns one signature per group of related failing cells.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from .algorithms import Test
from .geometry import Geometry

Cell = tuple[int, int]
LINE_MIN = 16   # failing cells needed in a subarray before a row or column counts as a line


@dataclass
class Signature:
    shape: str           # single, pair, cluster, row, row_pair, row_alias, col, col_pair, sa_col
    cause: str           # likely root cause (labels as in faults.CAUSES)
    cells: set[Cell] = field(default_factory=set)
    detail: str = ""


def _test_kind(t: Test) -> str:
    if t.name.startswith("Retention"):
        return "retention"
    if t.name.startswith("Hammer"):
        return "hammer"
    if t.name.startswith("Scan"):
        return "scan"
    return "march"


def _single_bit_cause(cells: set[Cell], fails: dict[Cell, set[int]], tests: list[Test]) -> str:
    kinds = {_test_kind(tests[i]) for c in cells for i in fails[c]}
    if kinds == {"retention"}:
        return "weak_retention"
    if kinds == {"hammer"}:
        return "row_hammer"
    if kinds <= {"retention", "hammer"}:
        return "weak_retention"
    scans = {i for i, t in enumerate(tests) if _test_kind(t) == "scan"}
    failed = set().union(*(fails[c] for c in cells))
    if scans and scans <= failed:
        return "single_cell"        # fails a plain write/read under every data pattern
    return "coupling"               # depends on neighbour data or on the march sequence


def _components(cells: set[Cell]) -> list[set[Cell]]:
    left, out = set(cells), []
    while left:
        stack = [left.pop()]
        comp = set(stack)
        while stack:
            r, c = stack.pop()
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    n = (r + dr, c + dc)
                    if n in left:
                        left.remove(n)
                        comp.add(n)
                        stack.append(n)
        out.append(comp)
    return out


def classify(fails: dict[Cell, set[int]], tests: list[Test], geo: Geometry) -> list[Signature]:
    sigs: list[Signature] = []
    by_sa: dict[int, set[Cell]] = {}
    for cell in fails:
        by_sa.setdefault(geo.subarray(cell[0]), set()).add(cell)

    row_lines: list[tuple[int, set[Cell]]] = []          # (row, cells)
    col_lines: list[tuple[int, int, set[Cell]]] = []     # (subarray, col, cells)
    loose: set[Cell] = set()
    for sa, cells in by_sa.items():
        rc = Counter(r for r, _ in cells)
        cc = Counter(c for _, c in cells)
        rows = {r for r, n in rc.items() if n >= LINE_MIN}
        cols = {c for c, n in cc.items() if n >= LINE_MIN}
        for r in rows:
            row_lines.append((r, {x for x in cells if x[0] == r}))
        for c in cols:
            col_lines.append((sa, c, {x for x in cells if x[1] == c and x[0] not in rows}))
        loose |= {x for x in cells if x[0] not in rows and x[1] not in cols}

    # Columns: a line in the same column on both sides of a sense-amp stripe is the stripe.
    used: set[int] = set()
    for i, (sa, c, cells) in enumerate(col_lines):
        if i in used:
            continue
        mate = next((j for j, (sb, d, _) in enumerate(col_lines)
                     if j not in used and j != i and d == c and abs(sb - sa) == 1), None)
        pair = next((j for j, (sb, d, _) in enumerate(col_lines)
                     if j not in used and j != i and sb == sa and abs(d - c) == 1), None)
        used.add(i)
        if mate is not None:
            used.add(mate)
            s = min(sa, col_lines[mate][0])
            sigs.append(Signature("sa_col", "sense_amp", cells | col_lines[mate][2],
                                  f"col {c} in subarrays {s} and {s + 1} (stripe {s})"))
        elif pair is not None:
            used.add(pair)
            sigs.append(Signature("col_pair", "bl_short", cells | col_lines[pair][2],
                                  f"cols {min(c, col_lines[pair][1])}-{max(c, col_lines[pair][1])}, subarray {sa}"))
        else:
            sigs.append(Signature("col", "bl_short", cells, f"col {c}, subarray {sa}"))

    # Rows: adjacent pair = wordline short; pair one address bit apart = decoder; else open.
    used = set()
    for i, (r, cells) in enumerate(row_lines):
        if i in used:
            continue
        used.add(i)
        adj = next((j for j, (q, _) in enumerate(row_lines)
                    if j not in used and q in geo.phys_neighbours(r)), None)
        alias = next((j for j, (q, _) in enumerate(row_lines) if j not in used
                      and bin(geo.log_row(q) ^ geo.log_row(r)).count("1") == 1), None)
        if adj is not None:
            used.add(adj)
            sigs.append(Signature("row_pair", "wl_short", cells | row_lines[adj][1],
                                  f"rows {r}/{row_lines[adj][0]}"))
        elif alias is not None:
            used.add(alias)
            q = row_lines[alias][0]
            bit = (geo.log_row(q) ^ geo.log_row(r)).bit_length() - 1
            sigs.append(Signature("row_alias", "row_decoder", cells | row_lines[alias][1],
                                  f"rows {r}/{q}, logical address bit {bit}"))
        else:
            first = min(c for _, c in cells)
            sigs.append(Signature("row", "wl_open", cells, f"row {r} from col {first}"))

    for comp in _components(loose):
        if len(comp) >= 3:
            sigs.append(Signature("cluster", "particle", comp, f"{len(comp)} cells"))
        else:
            shape = "single" if len(comp) == 1 else "pair"
            sigs.append(Signature(shape, _single_bit_cause(comp, fails, tests), comp))
    return sigs
