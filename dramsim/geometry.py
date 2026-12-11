"""Physical organisation of the simulated bank: subarrays, address scrambling, true/anti cells.

The bank is an open-bitline array: each sense-amp stripe sits between two subarrays and
compares a bitline from the subarray above with one from the subarray below. Cells on the
"reference" side of a stripe store inverted data (anti cells), so the same logical bit is a
charged capacitor in one subarray and a discharged one in the next.

Logical row addresses are scrambled before they reach the wordline drivers, as in real parts:
consecutive logical rows are not always physical neighbours. Tests that care about physical
adjacency (coupling, row hammer) must undo the scramble.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Geometry:
    subarrays: int = 16
    rows_per_sa: int = 512
    cols: int = 1024
    # Row-address scramble: within each 16-row block, when address bit 3 is set, bits 1..2
    # are inverted. Self-inverse, so the same function maps physical back to logical.
    scramble_mask: int = 0b110
    scramble_bit: int = 3

    @property
    def rows(self) -> int:
        return self.subarrays * self.rows_per_sa

    @property
    def cells(self) -> int:
        return self.rows * self.cols

    def phys_row(self, lrow: int) -> int:
        if (lrow >> self.scramble_bit) & 1:
            return lrow ^ self.scramble_mask
        return lrow

    def log_row(self, prow: int) -> int:
        return self.phys_row(prow)  # the scramble is an involution

    def subarray(self, prow: int) -> int:
        return prow // self.rows_per_sa

    def anti(self, prow: int) -> int:
        """1 if the cell stores inverted data (odd subarrays in this open-bitline layout)."""
        return self.subarray(prow) & 1

    def charged_value(self, prow: int) -> int:
        """Logical value that corresponds to a charged storage capacitor at this row."""
        return 1 ^ self.anti(prow)

    def phys_neighbours(self, prow: int) -> list[int]:
        """Rows sharing bitlines with prow and physically adjacent to it (same subarray)."""
        sa = self.subarray(prow)
        return [r for r in (prow - 1, prow + 1)
                if 0 <= r < self.rows and self.subarray(r) == sa]

    def sa_stripe_pair(self, stripe: int) -> tuple[int, int]:
        """Subarrays served by sense-amp stripe `stripe` (between subarray stripe and stripe+1)."""
        return stripe, stripe + 1
