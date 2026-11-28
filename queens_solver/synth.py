"""Synthetic Queens boards that look like LinkedIn screenshots.

Used for regression tests: we know the ground-truth regions, render them
into an image with UI noise around, run the whole vision pipeline and check
that we recover the same partition and a valid solution.
"""
from __future__ import annotations

import random
from typing import List, Optional, Tuple

import cv2
import numpy as np

# approximate LinkedIn Queens palette (BGR); includes deliberately close pairs
PALETTE = [
    (247, 200, 179),  # light blue
    (125, 196, 255),  # orange
    (233, 233, 223),  # light grey-blue
    (130, 222, 179),  # green
    (255, 147, 150),  # periwinkle
    (190, 140, 230),  # pink
    (100, 160, 230),  # darker orange
    (160, 255, 255),  # yellow
    (200, 200, 140),  # teal-ish
    (150, 230, 150),  # light green
    (220, 190, 255),  # lilac
    (170, 170, 170),  # grey
]


def random_solution(n: int, rng: random.Random) -> List[Tuple[int, int]]:
    """Random placement: one per row/col, no touching (rejection search)."""
    cols = list(range(n))
    while True:
        out: List[int] = []

        def bt(r):
            if r == n:
                return True
            cand = cols[:]
            rng.shuffle(cand)
            for c in cand:
                if c in out:
                    continue
                if out and abs(out[-1] - c) <= 1:
                    continue
                out.append(c)
                if bt(r + 1):
                    return True
                out.pop()
            return False

        if bt(0):
            return [(r, c) for r, c in enumerate(out)]


def random_regions(n: int, seed: int = 0) -> Tuple[List[List[int]], List[Tuple[int, int]]]:
    rng = random.Random(seed)
    queens = random_solution(n, rng)
    grid = [[-1] * n for _ in range(n)]
    frontier = []
    for i, (r, c) in enumerate(queens):
        grid[r][c] = i
        frontier.append((r, c))
    while frontier:
        idx = rng.randrange(len(frontier))
        r, c = frontier[idx]
        nbrs = [
            (r + dr, c + dc)
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1))
            if 0 <= r + dr < n and 0 <= c + dc < n and grid[r + dr][c + dc] == -1
        ]
        if not nbrs:
            frontier.pop(idx)
            continue
        rr, cc = rng.choice(nbrs)
        grid[rr][cc] = grid[r][c]
        frontier.append((rr, cc))
    return grid, queens


def unique_regions(n: int, seed: int = 0, tries: int = 4000):
    """Like random_regions but only returns puzzles with exactly one solution,
    as on LinkedIn. Returns None if none found within `tries`."""
    from .solver import QueensPuzzle

    for t in range(tries):
        g, q = random_regions(n, seed * 100003 + t)
        if QueensPuzzle(g).count_solutions(2) == 1:
            return g, q
    return None


def render(
    regions: List[List[int]],
    cell: int = 50,
    margin: Tuple[int, int, int, int] = (180, 60, 120, 300),
    dark_mode: bool = False,
    marks: Optional[List[Tuple[int, int]]] = None,
    seed: int = 0,
) -> np.ndarray:
    n = len(regions)
    top, left, bottom, right = margin
    side = n * cell
    bg = (27, 31, 35) if dark_mode else (243, 242, 238)
    img = np.full((top + side + bottom, left + side + right, 3), bg, np.uint8)
    rng = random.Random(seed)
    colours = PALETTE[:]
    rng.shuffle(colours)

    # some UI noise: header bar, grey buttons, text-ish lines
    cv2.rectangle(img, (0, 0), (img.shape[1], 50), (255, 255, 255) if not dark_mode else (40, 44, 48), -1)
    cv2.rectangle(img, (left, 70), (left + 200, 110), (200, 200, 200), -1)
    for i in range(6):
        y = top + side + 20 + i * 15
        cv2.line(img, (left, y), (left + rng.randint(80, side), y), (90, 90, 90), 2)
    cv2.circle(img, (left + side + 150, top + 60), 35, (180, 120, 60), -1)  # avatar

    x0, y0 = left, top
    for r in range(n):
        for c in range(n):
            cv2.rectangle(
                img,
                (x0 + c * cell, y0 + r * cell),
                (x0 + (c + 1) * cell, y0 + (r + 1) * cell),
                colours[regions[r][c] % len(colours)],
                -1,
            )
    # thin lines
    for k in range(n + 1):
        cv2.line(img, (x0 + k * cell, y0), (x0 + k * cell, y0 + side), (60, 60, 60), 1)
        cv2.line(img, (x0, y0 + k * cell), (x0 + side, y0 + k * cell), (60, 60, 60), 1)
    # thick region borders
    t = max(2, cell // 16)
    for r in range(n):
        for c in range(n):
            if c + 1 < n and regions[r][c] != regions[r][c + 1]:
                x = x0 + (c + 1) * cell
                cv2.line(img, (x, y0 + r * cell), (x, y0 + (r + 1) * cell), (0, 0, 0), t)
            if r + 1 < n and regions[r][c] != regions[r + 1][c]:
                y = y0 + (r + 1) * cell
                cv2.line(img, (x0 + c * cell, y), (x0 + (c + 1) * cell, y), (0, 0, 0), t)
    cv2.rectangle(img, (x0, y0), (x0 + side, y0 + side), (0, 0, 0), t + 1)

    # player marks ("X") on a few cells, to make sure they don't confuse us
    for (r, c) in marks or []:
        cx, cy = x0 + c * cell + cell // 2, y0 + r * cell + cell // 2
        d = cell // 6
        cv2.line(img, (cx - d, cy - d), (cx + d, cy + d), (70, 70, 70), 2)
        cv2.line(img, (cx - d, cy + d), (cx + d, cy - d), (70, 70, 70), 2)
    return img
