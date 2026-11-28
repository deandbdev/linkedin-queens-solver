"""Queens solver.

Rules (LinkedIn Queens):
  * exactly one queen per row, per column and per colored region
  * no two queens may touch, not even diagonally

Approach: constraint satisfaction with backtracking.
  * Variables are regions (each must receive exactly one queen).
  * Domain of a region = its cells that are still free.
  * MRV heuristic: always branch on the region with the fewest free cells.
    Small regions are the strongest constraint, so this collapses the
    search tree dramatically (typical 9x9 boards solve in < 1 ms).
  * Forward checking: after placing a queen we strike out its row, column
    and 8 neighbours; if any unfilled region ends up with zero candidates,
    we backtrack immediately.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

Cell = Tuple[int, int]


@dataclass
class SolveStats:
    nodes: int = 0
    backtracks: int = 0


@dataclass
class QueensPuzzle:
    regions: List[List[int]]  # regions[r][c] -> region id 0..n-1
    stats: SolveStats = field(default_factory=SolveStats)

    def __post_init__(self) -> None:
        n = len(self.regions)
        if any(len(row) != n for row in self.regions):
            raise ValueError("Board must be square")
        ids = {v for row in self.regions for v in row}
        if len(ids) != n:
            raise ValueError(
                f"{n}x{n} board needs exactly {n} regions, found {len(ids)}"
            )
        # normalise ids to 0..n-1
        remap = {old: new for new, old in enumerate(sorted(ids))}
        self.regions = [[remap[v] for v in row] for row in self.regions]
        self.n = n

    # ------------------------------------------------------------------
    def solve(self) -> Optional[List[Cell]]:
        n = self.n
        self.stats = SolveStats()
        cells_of = [[] for _ in range(n)]
        for r in range(n):
            for c in range(n):
                cells_of[self.regions[r][c]].append((r, c))

        blocked = [[0] * n for _ in range(n)]  # >0 means not available
        placed: List[Cell] = []

        def affected(r: int, c: int) -> List[Cell]:
            out = [(r, cc) for cc in range(n)] + [(rr, c) for rr in range(n)]
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    rr, cc = r + dr, c + dc
                    if 0 <= rr < n and 0 <= cc < n:
                        out.append((rr, cc))
            # also block the rest of the region
            out += cells_of[self.regions[r][c]]
            return list(set(out))

        remaining = set(range(n))

        def candidates(reg: int) -> List[Cell]:
            return [(r, c) for (r, c) in cells_of[reg] if blocked[r][c] == 0]

        def search() -> bool:
            self.stats.nodes += 1
            if not remaining:
                return True
            # MRV
            best, best_c = None, None
            for reg in remaining:
                cand = candidates(reg)
                if not cand:
                    return False  # forward-check failure
                if best_c is None or len(cand) < len(best_c):
                    best, best_c = reg, cand
                    if len(cand) == 1:
                        break
            remaining.discard(best)
            for (r, c) in best_c:
                aff = affected(r, c)
                for (rr, cc) in aff:
                    blocked[rr][cc] += 1
                placed.append((r, c))
                if search():
                    return True
                placed.pop()
                for (rr, cc) in aff:
                    blocked[rr][cc] -= 1
                self.stats.backtracks += 1
            remaining.add(best)
            return False

        return sorted(placed) if search() else None

    # ------------------------------------------------------------------
    def count_solutions(self, limit: int = 2) -> int:
        """Number of solutions, stopping at `limit`. Official puzzles have 1."""
        n = self.n
        found = 0
        cols, regs, prev = set(), set(), [None]

        def rec(r: int, last_c) -> None:
            nonlocal found
            if found >= limit:
                return
            if r == n:
                found += 1
                return
            for c in range(n):
                k = self.regions[r][c]
                if c in cols or k in regs or (last_c is not None and abs(c - last_c) <= 1):
                    continue
                cols.add(c); regs.add(k)
                rec(r + 1, c)
                cols.discard(c); regs.discard(k)

        rec(0, None)
        return found

    def is_valid_solution(self, queens: Sequence[Cell]) -> bool:
        n = self.n
        if len(queens) != n:
            return False
        rows = {r for r, _ in queens}
        cols = {c for _, c in queens}
        regs = {self.regions[r][c] for r, c in queens}
        if len(rows) != n or len(cols) != n or len(regs) != n:
            return False
        qs = list(queens)
        for i in range(len(qs)):
            for j in range(i + 1, len(qs)):
                if abs(qs[i][0] - qs[j][0]) <= 1 and abs(qs[i][1] - qs[j][1]) <= 1:
                    return False
        return True

    def to_ascii(self, queens: Sequence[Cell] = ()) -> str:
        letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        qset = set(queens)
        lines = []
        for r in range(self.n):
            lines.append(
                " ".join(
                    "♛" if (r, c) in qset else letters[self.regions[r][c]].lower()
                    for c in range(self.n)
                )
            )
        return "\n".join(lines)
