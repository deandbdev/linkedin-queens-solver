"""Draw the solution on top of the original screenshot."""
from __future__ import annotations

from typing import Iterable, Tuple

import cv2
import numpy as np

from .vision.board import Board


def draw_crown(img: np.ndarray, cx: int, cy: int, size: int) -> None:
    s = size
    pts = np.array(
        [
            (cx - s, cy + s // 2),
            (cx - s, cy - s // 2),
            (cx - s // 2, cy),
            (cx, cy - s),
            (cx + s // 2, cy),
            (cx + s, cy - s // 2),
            (cx + s, cy + s // 2),
        ],
        np.int32,
    )
    cv2.fillPoly(img, [pts], (20, 20, 20), lineType=cv2.LINE_AA)
    cv2.polylines(img, [pts], True, (255, 255, 255), max(1, s // 6), cv2.LINE_AA)


def overlay_queens(img: np.ndarray, board: Board, queens: Iterable[Tuple[int, int]]) -> np.ndarray:
    out = img.copy()
    size = int(board.w / board.n * 0.28)
    for r, c in queens:
        cx, cy = board.cell_center(r, c)
        draw_crown(out, cx, cy, size)
    cv2.rectangle(out, (board.x, board.y), (board.x + board.w, board.y + board.h), (0, 170, 0), 2)
    return out
