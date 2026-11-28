"""Locate a grid puzzle board in a screenshot and estimate its size.

Problems this solves (the "real" engineering of the project):

1. Where is the board?  The screenshot contains the LinkedIn UI, ads,
   a timer, maybe the taskbar.  Puzzle cells are saturated pastel colours,
   the surrounding UI is mostly white / grey (light theme) or near-black
   (dark theme).  So: saturation mask -> morphological close to bridge the
   grid lines -> largest roughly-square component.

2. How many cells?  Queens ranges from 5x5 up to 11x11 and nothing in the
   image says which.  We score every candidate N by the *contrast* between
   the darkness profile at the expected grid-line positions and at the
   expected cell centres.  The true N wins because:
     * 2N puts half its "lines" in cell centres  -> contrast collapses
     * N/2 puts its "centres" on real lines     -> contrast collapses
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import cv2
import numpy as np


@dataclass
class Board:
    x: int
    y: int
    w: int
    h: int
    n: int

    def cell_rect(self, r: int, c: int) -> Tuple[int, int, int, int]:
        cw, ch = self.w / self.n, self.h / self.n
        return (
            int(self.x + c * cw),
            int(self.y + r * ch),
            int(round(cw)),
            int(round(ch)),
        )

    def cell_center(self, r: int, c: int) -> Tuple[int, int]:
        cw, ch = self.w / self.n, self.h / self.n
        return int(self.x + (c + 0.5) * cw), int(self.y + (r + 0.5) * ch)


class BoardNotFound(RuntimeError):
    pass


def _background_lab(img: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).reshape(-1, 3)
    # the most common colour is the page background
    q = (lab // 8).astype(np.int32)
    keys = q[:, 0] * 1024 + q[:, 1] * 32 + q[:, 2]
    vals, counts = np.unique(keys, return_counts=True)
    mode = vals[np.argmax(counts)]
    return lab[keys == mode].mean(axis=0)


def find_board_rect(img: np.ndarray, min_side: int = 80) -> Tuple[int, int, int, int]:
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    bg = _background_lab(img)
    sat, val = hsv[:, :, 1], hsv[:, :, 2]
    far_from_bg = np.linalg.norm(lab - bg, axis=2) > 22
    # cell pixels: bright and either saturated or clearly not the background
    cells = ((val > 130) & ((sat > 35) | far_from_bg)).astype(np.uint8) * 255

    k = max(3, min(img.shape[:2]) // 120)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * k + 1, 2 * k + 1))
    # opening first removes thin anti-aliasing / JPEG halos around text and
    # icons; otherwise closing would chain them onto the board
    small = cv2.getStructuringElement(cv2.MORPH_RECT, (k + 2, k + 2))
    opened = cv2.morphologyEx(cells, cv2.MORPH_OPEN, small)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best, best_area = None, 0
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w < min_side or h < min_side:
            continue
        # fill internal holes (pale regions close to the background colour)
        filled = np.zeros((h, w), np.uint8)
        cv2.drawContours(filled, [cnt - [x, y]], -1, 255, -1)
        fill = filled.mean() / 255
        if fill < 0.6:
            continue
        rect = _snap_to_outer_border(img, bg, x, y, w, h)
        rw, rh = rect[2], rect[3]
        if not 0.88 < rw / rh < 1.14:
            continue
        if rw * rh > best_area:
            best, best_area = rect, rw * rh
    if best is None:
        raise BoardNotFound(
            "No square colourful board found. Crop closer to the puzzle or "
            "make sure the whole board is visible."
        )
    return best


def _snap_to_outer_border(img, bg_lab, x, y, w, h):
    """Snap every edge of the colour-mask rectangle to the centre of the
    board's thick dark outer border.

    The colour mask is only approximate: JPEG halos make it a pixel or two
    too big, and a pale region touching the edge makes it a whole cell too
    small.  So for each side we look at a window around the edge (30% out,
    10% in), find runs of lines that are dark along >70% of their length,
    and take the centre of the run nearest to the mask edge.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    H, W = gray.shape
    bg_bgr = cv2.cvtColor(np.uint8([[bg_lab]]), cv2.COLOR_LAB2BGR)
    bg_gray = float(cv2.cvtColor(bg_bgr, cv2.COLOR_BGR2GRAY)[0, 0])
    # light theme: clearly dark lines; dark theme: near-black lines
    thr = min(75.0, bg_gray - 60) if bg_gray > 80 else max(8.0, bg_gray * 0.55)
    dark = gray < thr

    def snap(edge, outward, length, frac_at):
        out_reach, in_reach = int(0.3 * length) + 3, int(0.1 * length) + 2
        positions = range(edge - outward * in_reach, edge + outward * out_reach, outward)
        flags = [(p, frac_at(p) > 0.7) for p in positions]
        runs, cur = [], []
        for p, f in flags:
            if f:
                cur.append(p)
            elif cur:
                runs.append(cur)
                cur = []
        if cur:
            runs.append(cur)
        if not runs:
            return None

        def dist(run):
            lo, hi = min(run), max(run)
            return 0 if lo <= edge <= hi else min(abs(lo - edge), abs(hi - edge))

        best = min(runs, key=dist)
        return (min(best) + max(best)) / 2

    def col_frac(y0, y1):
        return lambda cx: dark[y0:y1, cx].mean() if 0 <= cx < W else 0.0

    def row_frac(x0, x1):
        return lambda cy: dark[cy, x0:x1].mean() if 0 <= cy < H else 0.0

    x0, x1, y0, y1 = x, x + w - 1, y, y + h - 1
    for _ in range(2):
        l = snap(x0, -1, w, col_frac(y0, y1 + 1))
        r = snap(x1, +1, w, col_frac(y0, y1 + 1))
        x0 = int(round(l)) if l is not None else x0
        x1 = int(round(r)) if r is not None else x1
        t = snap(y0, -1, h, row_frac(x0, x1 + 1))
        b = snap(y1, +1, h, row_frac(x0, x1 + 1))
        y0 = int(round(t)) if t is not None else y0
        y1 = int(round(b)) if b is not None else y1
    return x0, y0, x1 - x0, y1 - y0


def _profile_score(profile: np.ndarray, n: int) -> float:
    L = len(profile)
    step = L / n
    win = max(1, int(step * 0.08))
    lines, centres = [], []
    for k in range(1, n):
        p = int(round(k * step))
        lines.append(profile[max(0, p - win) : p + win + 1].max())
    for k in range(n):
        p = int(round((k + 0.5) * step))
        centres.append(profile[max(0, p - win) : p + win + 1].mean())
    # use a low quantile of line darkness: *every* boundary must be a line
    return float(np.quantile(lines, 0.2) - np.mean(centres))


def _inhomogeneity(lab: np.ndarray, n: int) -> float:
    """Mean colour spread inside the central part of each candidate cell.
    Low for the true N (each cell is one flat pastel), high for N/2 where a
    'cell' straddles grid lines and several regions."""
    H, W = lab.shape[:2]
    spreads = []
    for r in range(n):
        for c in range(n):
            y0, y1 = int((r + 0.2) * H / n), int((r + 0.8) * H / n)
            x0, x1 = int((c + 0.2) * W / n), int((c + 0.8) * W / n)
            patch = lab[y0:y1, x0:x1].reshape(-1, 3)
            q = np.percentile(patch, [10, 90], axis=0)
            spreads.append(float(np.linalg.norm(q[1] - q[0])))
    return float(np.median(spreads))


def estimate_n(crop: np.ndarray, n_range=range(4, 13)) -> int:
    """Pick N using two independent cues.

    1. grid-line contrast (darkness at expected lines minus at cell centres)
       rejects 2N, whose 'lines' fall in the middle of real cells;
    2. colour homogeneity of cells rejects N/2, whose 'cells' contain lines
       and several colours.  Thin 1px lines fade when a screenshot is scaled
       down, so cue 1 alone tends to prefer N/2 - hence cue 2.
    """
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32)
    dark = 255.0 - gray
    col_prof = np.median(dark, axis=0)
    row_prof = np.median(dark, axis=1)
    line = {n: _profile_score(col_prof, n) + _profile_score(row_prof, n) for n in n_range}
    cands = [n for n in n_range if line[n] > 0]
    if not cands:
        return max(line, key=line.get)
    inh = {n: _inhomogeneity(lab, n) for n in cands}
    floor = min(inh.values())
    # smallest N whose cells are (nearly) as flat as the flattest candidate
    for n in sorted(cands):
        if inh[n] <= floor * 1.5 + 4:
            return n
    return max(line, key=line.get)


def locate_board(img: np.ndarray, n: int | None = None) -> Board:
    x, y, w, h = find_board_rect(img)
    crop = img[y : y + h, x : x + w]
    if n is None:
        n = estimate_n(crop)
    return Board(x, y, w, h, n)
