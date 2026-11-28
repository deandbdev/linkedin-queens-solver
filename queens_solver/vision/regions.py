"""Turn the cells of a located board into colour-region ids.

Each cell is summarised by the median colour of its central patch (median,
not mean, so a queen icon or an "X" mark the player already placed does not
shift the colour).  Colours are compared in CIE Lab, where Euclidean
distance roughly matches how different two colours *look* — LinkedIn uses
several close pastels (two greens, two oranges) that are easy to confuse in
RGB.

Clustering: we know there must be exactly N regions, so we run
agglomerative clustering (average linkage) down to N clusters.  With at
most 12x12 = 144 points this is instant and needs no sklearn.
A sanity check then reports how separated the clusters are, so the CLI can
warn when the screenshot is too blurry or the colours were mis-read.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

import cv2
import numpy as np

from .board import Board


@dataclass
class RegionResult:
    regions: List[List[int]]
    cell_lab: np.ndarray          # (n*n, 3)
    centroids: np.ndarray         # (n, 3)
    separation: float             # confidence: first rejected / last accepted edge


def cell_colours(img: np.ndarray, board: Board) -> np.ndarray:
    """Median Lab colour of each cell, sampled from four patches near the
    corners.  The centre is skipped on purpose: that is where the player's
    X marks and queen icons are drawn, and in a JPEG their ringing tints
    the cell almost as much as the difference between two LinkedIn greens."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    out = []
    for r in range(board.n):
        for c in range(board.n):
            x, y, w, h = board.cell_rect(r, c)
            a0, a1 = 0.18, 0.32
            samples = []
            for fy in ((a0, a1), (1 - a1, 1 - a0)):
                for fx in ((a0, a1), (1 - a1, 1 - a0)):
                    ys, ye = y + int(fy[0] * h), y + max(int(fy[1] * h), int(fy[0] * h) + 1)
                    xs, xe = x + int(fx[0] * w), x + max(int(fx[1] * w), int(fx[0] * w) + 1)
                    samples.append(lab[ys:ye, xs:xe].reshape(-1, 3))
            out.append(np.median(np.concatenate(samples), axis=0))
    return np.array(out)


def border_thickness(img: np.ndarray, board: Board) -> dict:
    """Thickness (px) of the dark line between every pair of 4-neighbours.
    LinkedIn draws region boundaries as thick lines and in-region grid lines
    as thin ones, so this is a colour-independent second opinion."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    n = board.n
    cw, ch = board.w / n, board.h / n
    out = {}

    def thickness(profile: np.ndarray) -> float:
        lo, hi = np.percentile(profile, 5), np.percentile(profile, 95)
        if hi - lo < 25:
            return 0.0
        return float((profile < (lo + hi) / 2).sum())

    for r in range(n):
        for c in range(n):
            i = r * n + c
            if c + 1 < n:  # vertical line to the right
                xb = board.x + (c + 1) * cw
                span = int(cw * 0.25)
                ys = [int(board.y + (r + f) * ch) for f in np.linspace(0.25, 0.75, 7)]
                vals = [thickness(gray[yy, int(xb) - span : int(xb) + span + 1]) for yy in ys]
                out[(i, i + 1)] = float(np.median(vals))
            if r + 1 < n:
                yb = board.y + (r + 1) * ch
                span = int(ch * 0.25)
                xs = [int(board.x + (c + f) * cw) for f in np.linspace(0.25, 0.75, 7)]
                vals = [thickness(gray[int(yb) - span : int(yb) + span + 1, xx]) for xx in xs]
                out[(i, i + n)] = float(np.median(vals))
    return out


def agglomerate(points: np.ndarray, k: int) -> np.ndarray:
    """Average-linkage agglomerative clustering via the Lance-Williams update
    (O(m^2) per merge, fully vectorised)."""
    m = len(points)
    D = np.linalg.norm(points[:, None] - points[None], axis=2)
    np.fill_diagonal(D, np.inf)
    size = np.ones(m)
    alive = np.ones(m, dtype=bool)
    owner = np.arange(m)  # point -> representative cluster index
    for _ in range(m - k):
        i, j = np.unravel_index(np.argmin(D), D.shape)
        if i > j:
            i, j = j, i
        new = (size[i] * D[i] + size[j] * D[j]) / (size[i] + size[j])
        D[i, :] = new
        D[:, i] = new
        D[i, i] = np.inf
        D[j, :] = np.inf
        D[:, j] = np.inf
        size[i] += size[j]
        alive[j] = False
        owner[owner == j] = i
    reps = {rep: idx for idx, rep in enumerate(np.flatnonzero(alive))}
    return np.array([reps[o] for o in owner])


def kruskal_regions(points: np.ndarray, n: int, borders: dict | None = None):
    """Spatially-aware segmentation: regions are *connected* groups of
    similar colour.

    Build the 4-neighbour grid graph with edge weight = Lab distance, then run
    Kruskal and stop when exactly n components remain (a minimum spanning
    forest with n trees).  Two separate regions that happen to share almost
    the same pastel are still told apart as long as they don't touch, and
    a cell slightly tinted by an X mark still joins its neighbours, because
    only *adjacent* cells are ever compared.

    Returns labels and the "gap": weight of the first rejected edge divided
    by the last accepted one — a confidence score for the segmentation.
    """
    m = len(points)
    border_penalty = {}
    if borders:
        t = np.array(list(borders.values()))
        lo, hi = np.percentile(t, 10), np.percentile(t, 95)
        if hi >= max(lo * 1.6, lo + 1.5):  # thin and thick lines are distinguishable
            cut = (lo + hi) / 2
            border_penalty = {k: (40.0 if v >= cut else 0.0) for k, v in borders.items()}
    edges = []
    for i in range(m):
        r, c = divmod(i, n)
        for j in ((i + 1) if c + 1 < n else None, (i + n) if r + 1 < n else None):
            if j is not None:
                w = float(np.linalg.norm(points[i] - points[j]))
                if borders:
                    w += border_penalty.get((i, j), 0.0)
                edges.append((w, i, j))
    edges.sort()
    parent = list(range(m))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    comps, last_w, gap_w = m, 0.0, None
    for w, i, j in edges:
        a, b = find(i), find(j)
        if a == b:
            continue
        if comps == n:
            gap_w = w
            break
        parent[a] = b
        comps -= 1
        last_w = w
    roots = {}
    labels = np.array([roots.setdefault(find(i), len(roots)) for i in range(m)])
    gap = (gap_w if gap_w is not None else last_w + 1) / max(last_w, 1.0)
    return labels, gap


def extract_regions(img: np.ndarray, board: Board) -> RegionResult:
    n = board.n
    pts = cell_colours(img, board)
    labels, gap = kruskal_regions(pts, n, border_thickness(img, board))
    cents = np.array([pts[labels == i].mean(axis=0) for i in range(n)])
    regions = labels.reshape(n, n).tolist()
    return RegionResult(regions, pts, cents, gap)
