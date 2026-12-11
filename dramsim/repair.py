"""Redundancy analysis: cover every failing cell of a subarray with spare rows and columns.

Finding a cover with at most R rows and C columns is NP-complete in general (it is a
constrained bipartite vertex cover), so production repair analysis combines:

1. must-repair: a row with more failing cells than the spare columns left can only be fixed
   by a spare row (and the same for columns); applied until nothing changes;
2. an early abort when the remaining fails cannot possibly fit;
3. a search on what is left. Here an exact branch and bound (every failing cell is covered
   by its row or its column, so branch on that choice) is compared with the greedy
   "line with the most fails first" heuristic used when tester time is short.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from .geometry import Geometry

Cell = tuple[int, int]


@dataclass(frozen=True)
class Spares:
    rows: int = 4   # per subarray
    cols: int = 4   # per subarray


@dataclass
class RepairResult:
    ok: bool
    rows: set[int]
    cols: set[int]


def must_repair(fails: set[Cell], R: int, C: int):
    """Apply must-repair rules. Returns (rows, cols, remaining fails, R left, C left) or None."""
    rows: set[int] = set()
    cols: set[int] = set()
    rem = set(fails)
    changed = True
    while changed and rem:
        changed = False
        rc = Counter(r for r, _ in rem)
        for r, n in rc.items():
            if n > C:
                if R == 0:
                    return None
                rows.add(r)
                R -= 1
                rem = {x for x in rem if x[0] != r}
                changed = True
        cc = Counter(c for _, c in rem)
        for c, n in cc.items():
            if n > R:
                if C == 0:
                    return None
                cols.add(c)
                C -= 1
                rem = {x for x in rem if x[1] != c}
                changed = True
    return rows, cols, rem, R, C


def _bnb(rem: frozenset[Cell], R: int, C: int):
    if not rem:
        return set(), set()
    max_row = max(Counter(r for r, _ in rem).values())
    max_col = max(Counter(c for _, c in rem).values())
    if len(rem) > R * max_row + C * max_col:
        return None   # even the fullest lines cannot cover everything left
    r, c = min(rem)
    if R:
        sub = _bnb(frozenset(x for x in rem if x[0] != r), R - 1, C)
        if sub is not None:
            return sub[0] | {r}, sub[1]
    if C:
        sub = _bnb(frozenset(x for x in rem if x[1] != c), R, C - 1)
        if sub is not None:
            return sub[0], sub[1] | {c}
    return None


def _greedy(rem: set[Cell], R: int, C: int):
    rows: set[int] = set()
    cols: set[int] = set()
    rem = set(rem)
    while rem:
        rc = Counter(r for r, _ in rem) if R else Counter()
        cc = Counter(c for _, c in rem) if C else Counter()
        best_r = rc.most_common(1)[0] if rc else (None, 0)
        best_c = cc.most_common(1)[0] if cc else (None, 0)
        if best_r[1] == 0 and best_c[1] == 0:
            return None
        if best_r[1] >= best_c[1]:
            rows.add(best_r[0])
            R -= 1
            rem = {x for x in rem if x[0] != best_r[0]}
        else:
            cols.add(best_c[0])
            C -= 1
            rem = {x for x in rem if x[1] != best_c[0]}
    return rows, cols


def repair_subarray(fails: set[Cell], spares: Spares, method: str = "exact") -> RepairResult:
    mr = must_repair(fails, spares.rows, spares.cols)
    if mr is None:
        return RepairResult(False, set(), set())
    rows, cols, rem, R, C = mr
    sol = _bnb(frozenset(rem), R, C) if method == "exact" else _greedy(rem, R, C)
    if sol is None:
        return RepairResult(False, rows, cols)
    return RepairResult(True, rows | sol[0], cols | sol[1])


def repair_die(fails: set[Cell], geo: Geometry, spares: Spares, method: str = "exact"):
    """Repair every subarray independently. Returns (ok, repaired rows, repaired (sa, col))."""
    by_sa: dict[int, set[Cell]] = {}
    for r, c in fails:
        by_sa.setdefault(geo.subarray(r), set()).add((r, c))
    rows: set[int] = set()
    cols: set[tuple[int, int]] = set()
    for sa, f in by_sa.items():
        res = repair_subarray(f, spares, method)
        if not res.ok:
            return False, rows, cols
        rows |= res.rows
        cols |= {(sa, c) for c in res.cols}
    return True, rows, cols


def covered(cell: Cell, geo: Geometry, rows: set[int], cols: set[tuple[int, int]]) -> bool:
    r, c = cell
    return r in rows or (geo.subarray(r), c) in cols
