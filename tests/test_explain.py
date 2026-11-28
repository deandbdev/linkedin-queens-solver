from pathlib import Path

import cv2
import numpy as np
import pytest

from queens_solver.carousel import build
from queens_solver.explain import Explainer, colour_names
from queens_solver.solver import QueensPuzzle
from queens_solver.synth import unique_regions
from queens_solver.vision.board import locate_board
from queens_solver.vision.regions import extract_regions

ROOT = Path(__file__).resolve().parent.parent
REAL = ROOT / "samples" / "real_8x8_light.png"


def _load(p):
    return cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)


@pytest.mark.parametrize("n", [5, 6, 7, 8])
def test_steps_are_sound_on_unique_puzzles(n):
    """Every step only removes cells that are not in the (unique) solution,
    and the steps end exactly at the solver's answer - without guessing."""
    for seed in range(3):
        found = unique_regions(n, seed)
        assert found is not None
        regions, _ = found
        ex = Explainer(regions)
        steps = ex.steps()
        for s in steps:
            assert not (s.eliminated & ex.solution)
            assert s.rule != "guess"
        assert sorted(ex.queens) == sorted(ex.solution)


def test_count_solutions():
    regions, _ = unique_regions(6, 0)
    assert QueensPuzzle(regions).count_solutions() == 1


@pytest.mark.parametrize("lang", ["en", "bg"])
def test_real_screenshot_explained_without_guessing(lang, tmp_path):
    img = _load(REAL)
    board = locate_board(img)
    reg = extract_regions(img, board)
    names = colour_names(reg.centroids, lang)
    assert len({nm for nm, _ in names}) == board.n  # every region gets its own name
    ex = Explainer(reg.regions, names, lang)
    steps = ex.steps()
    assert steps and all(s.rule != "guess" for s in steps)
    assert sorted(ex.queens) == sorted(ex.solution)
    pngs, pdf = build(img, board, steps, tmp_path, lang)
    assert len(pngs) == len(steps) and pdf.exists() and pdf.stat().st_size > 10_000
