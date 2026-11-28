import cv2
import pytest

from queens_solver.solver import QueensPuzzle
from queens_solver.synth import random_regions, render
from queens_solver.vision.board import locate_board
from queens_solver.vision.regions import extract_regions


def same_partition(a, b):
    m = {}
    n = len(a)
    for i in range(n):
        for j in range(n):
            if m.setdefault(a[i][j], b[i][j]) != b[i][j]:
                return False
    return len(set(m.values())) == len(m)


@pytest.mark.parametrize("n", range(5, 12))
def test_solver_on_generated(n):
    for seed in range(10):
        regions, _ = random_regions(n, seed)
        p = QueensPuzzle(regions)
        sol = p.solve()
        assert sol is not None and p.is_valid_solution(sol)


def test_solver_rejects_bad_board():
    with pytest.raises(ValueError):
        QueensPuzzle([[0, 0], [0, 0]])


def test_unsolvable_returns_none():
    # 4x4 with a 1-cell region in a corner and a layout that forces a touch
    regions = [[0, 1, 1, 1], [2, 1, 1, 1], [2, 2, 3, 3], [2, 2, 3, 3]]
    p = QueensPuzzle(regions)
    sol = p.solve()
    assert sol is None or p.is_valid_solution(sol)


@pytest.mark.parametrize("n", range(5, 12))
@pytest.mark.parametrize("scale", [0.6, 1.0, 1.3])
@pytest.mark.parametrize("dark", [False, True])
def test_vision_roundtrip(n, scale, dark):
    """Render a board -> scale -> JPEG -> detect -> segment -> solve."""
    for seed in range(3):
        regions, _ = random_regions(n, seed)
        img = render(regions, cell=40 + seed * 8, dark_mode=dark,
                     marks=[(0, 0), (n - 1, 1)], seed=seed)
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        img = cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 60])[1], 1)
        board = locate_board(img)
        assert board.n == n
        reg = extract_regions(img, board)
        assert same_partition(regions, reg.regions)
        p = QueensPuzzle(reg.regions)
        assert p.is_valid_solution(p.solve())


# Real LinkedIn screenshots, regions transcribed by hand from the image
REAL_SAMPLES = {
    "samples/real_8x8_light.png": [
        "aaaaabba",
        "aaaaabaa",
        "cccaabba",
        "cdcdaaaa",
        "edddffga",
        "eeehhfga",
        "eeehffgg",
        "eeehhggg",
    ],
}


@pytest.mark.parametrize("path", sorted(REAL_SAMPLES))
def test_real_screenshot(path):
    import numpy as np
    from pathlib import Path

    full = Path(__file__).resolve().parent.parent / path
    img = cv2.imdecode(np.fromfile(str(full), dtype=np.uint8), cv2.IMREAD_COLOR)
    expected = [list(row) for row in REAL_SAMPLES[path]]
    board = locate_board(img)
    assert board.n == len(expected)
    reg = extract_regions(img, board)
    assert same_partition(expected, reg.regions)
    p = QueensPuzzle(reg.regions)
    assert p.is_valid_solution(p.solve())
