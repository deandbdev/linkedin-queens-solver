"""Command line entry point.

    python -m queens_solver screenshot.png       # solve from file
    python -m queens_solver --clipboard --show   # Win+Shift+S, then run this
    python -m queens_solver shot.png --n 9 --debug
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from .solver import QueensPuzzle
from .render import overlay_queens
from .vision.board import BoardNotFound, locate_board
from .vision.regions import extract_regions


def load_image(path: str | None, clipboard: bool) -> np.ndarray:
    if clipboard:
        from PIL import ImageGrab

        im = ImageGrab.grabclipboard()
        if im is None or isinstance(im, list):
            sys.exit("Clipboard has no image. Take a screenshot first (Win+Shift+S).")
        return cv2.cvtColor(np.array(im.convert("RGB")), cv2.COLOR_RGB2BGR)
    if not path:
        sys.exit("Give an image path or use --clipboard")
    data = np.fromfile(path, dtype=np.uint8)  # works with non-ASCII Windows paths
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        sys.exit(f"Cannot read image: {path}")
    return img


def solve_screenshot(args) -> int:
    img = load_image(args.image, args.clipboard)
    t0 = time.perf_counter()
    try:
        board = locate_board(img, n=args.n)
    except BoardNotFound as e:
        print(f"[!] {e}")
        return 2
    t1 = time.perf_counter()
    reg = extract_regions(img, board)
    t2 = time.perf_counter()
    print(f"Board at x={board.x} y={board.y} size={board.w}x{board.h}, grid {board.n}x{board.n}")
    if reg.separation < 1.5:
        print(f"[!] Colours are close together (separation {reg.separation:.2f}); "
              "result may be wrong. Try a sharper screenshot or --n.")
    puzzle = QueensPuzzle(reg.regions)
    queens = puzzle.solve()
    t3 = time.perf_counter()
    if args.debug:
        print(puzzle.to_ascii())
    if queens is None:
        print("[!] No solution for the regions I read - the board was probably mis-detected.")
        print(puzzle.to_ascii())
        return 3
    print(puzzle.to_ascii(queens))
    print(
        f"detect {1000*(t1-t0):.0f} ms | regions {1000*(t2-t1):.0f} ms | "
        f"solve {1000*(t3-t2):.1f} ms ({puzzle.stats.nodes} nodes, {puzzle.stats.backtracks} backtracks)"
    )
    out = overlay_queens(img, board, queens)
    out_path = Path(args.out or (Path(args.image).with_suffix("").as_posix() + "_solved.png"
                                  if args.image else "solved.png"))
    ok, buf = cv2.imencode(".png", out)
    buf.tofile(str(out_path))
    print(f"Saved {out_path}")
    if args.show:
        from PIL import Image

        Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB)).show()
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        prog="queens_solver",
        description="Solve a LinkedIn Queens puzzle from a screenshot",
    )
    p.add_argument("image", nargs="?", help="screenshot file (PNG/JPG)")
    p.add_argument("--clipboard", action="store_true", help="read the screenshot from the clipboard")
    p.add_argument("--n", type=int, help="force grid size if auto-detection fails")
    p.add_argument("--out", help="output image path (default: <image>_solved.png)")
    p.add_argument("--show", action="store_true", help="open the result image")
    p.add_argument("--debug", action="store_true", help="print the regions that were read")
    return solve_screenshot(p.parse_args(argv))
