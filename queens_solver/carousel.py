"""Turn explanation steps into images: one PNG per step plus a PDF carousel
sized for a LinkedIn document post (1080x1350, 4:5).

Visual language on every slide
  * crowns            queens placed so far
  * grey wash + x     cells already ruled out
  * accent outline    the CAUSE: what you should look at
  * red x             cells ruled out IN THIS STEP
  * green ring        the queen placed IN THIS STEP
"""
from __future__ import annotations

import textwrap
from pathlib import Path
from typing import List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .explain import RULE_TITLES, Step
from .vision.board import Board

Cell = Tuple[int, int]

W, H = 1080, 1350
BG = (250, 249, 246)
INK = (28, 28, 30)
MUTED = (110, 110, 115)
ACCENT = (37, 99, 235)      # cause outline
RED = (220, 38, 38)         # eliminated this step
GREEN = (22, 163, 74)       # placed this step
REPO = "github.com/deandbdev/linkedin-queens-solver"

TEXT = {
    "en": {
        "step": "Step {i} of {n}",
        "cover_title": "Today's Queens,\nsolved without guessing",
        "cover_sub": "{n} logical steps. Swipe through →",
        "rules": "One queen per row, column and colour.\nQueens may not touch, not even diagonally.",
        "end_title": "Solved.",
        "end_sub": "{q} queens, {n} steps, no guessing.",
        "end_cta": "Solver + step explainer (Python, OpenCV):",
        "legend": "Blue = look here   Red = ruled out   Green = new queen",
        "falls_title": "The rest falls into place",
        "falls": "Now it falls into place: every remaining region has just one free cell "
                 "left. Queens at {cells}.",
    },
    "bg": {
        "step": "Стъпка {i} от {n}",
        "cover_title": "Днешният Queens,\nрешен без налучкване",
        "cover_sub": "{n} логически стъпки. Разгледай →",
        "rules": "По една корона на ред, колона и цвят.\nКороните не се допират, дори по диагонал.",
        "end_title": "Решено.",
        "end_sub": "{q} корони, {n} стъпки, без налучкване.",
        "end_cta": "Solver + обяснения стъпка по стъпка (Python, OpenCV):",
        "legend": "Синьо = виж тук   Червено = отпада   Зелено = нова корона",
        "falls_title": "Останалото се нарежда само",
        "falls": "Оттук всичко се нарежда: във всеки останал регион има по една "
                 "свободна клетка. Корони на {cells}.",
    },
}

_FONT_REG = ["segoeui.ttf", "arial.ttf", "DejaVuSans.ttf",
             "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
_FONT_BOLD = ["segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    for name in (_FONT_BOLD if bold else _FONT_REG):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


# ----------------------------------------------------------------------------
def _board_image(img_bgr: np.ndarray, board: Board, side: int) -> Tuple[Image.Image, float]:
    pad = max(2, board.w // 60)
    y0, x0 = max(0, board.y - pad), max(0, board.x - pad)
    crop = img_bgr[y0 : board.y + board.h + pad, x0 : board.x + board.w + pad]
    pil = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)).convert("RGBA")
    scale = side / pil.width
    pil = pil.resize((side, int(pil.height * scale)), Image.LANCZOS)
    return pil, scale


def _cell_box(board: Board, r: int, c: int, scale: float) -> Tuple[float, float, float, float]:
    pad = max(2, board.w // 60)
    cw, ch = board.w / board.n, board.h / board.n
    x = (c * cw + pad) * scale
    y = (r * ch + pad) * scale
    return x, y, x + cw * scale, y + ch * scale


def _crown(d: ImageDraw.ImageDraw, box, colour=INK, outline=(255, 255, 255)) -> None:
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    s = (x1 - x0) * 0.28
    pts = [(cx - s, cy + s * 0.55), (cx - s, cy - s * 0.45), (cx - s * 0.5, cy),
           (cx, cy - s * 0.9), (cx + s * 0.5, cy), (cx + s, cy - s * 0.45), (cx + s, cy + s * 0.55)]
    d.polygon(pts, fill=colour, outline=outline, width=max(2, int(s / 6)))


def _x(d: ImageDraw.ImageDraw, box, colour, frac=0.16, width=3) -> None:
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    s = (x1 - x0) * frac
    d.line([(cx - s, cy - s), (cx + s, cy + s)], fill=colour, width=width)
    d.line([(cx - s, cy + s), (cx + s, cy - s)], fill=colour, width=width)


def _outline_cells(d: ImageDraw.ImageDraw, board: Board, cells: Set[Cell], scale: float,
                   colour, width: int) -> None:
    """Draw only the outer perimeter of a set of cells (like a region border)."""
    for (r, c) in cells:
        x0, y0, x1, y1 = _cell_box(board, r, c, scale)
        if (r - 1, c) not in cells:
            d.line([(x0, y0), (x1, y0)], fill=colour, width=width)
        if (r + 1, c) not in cells:
            d.line([(x0, y1), (x1, y1)], fill=colour, width=width)
        if (r, c - 1) not in cells:
            d.line([(x0, y0), (x0, y1)], fill=colour, width=width)
        if (r, c + 1) not in cells:
            d.line([(x1, y0), (x1, y1)], fill=colour, width=width)


def render_board_state(img_bgr: np.ndarray, board: Board, side: int, *,
                       queens: Sequence[Cell] = (), candidates: Optional[Set[Cell]] = None,
                       cause: Set[Cell] = frozenset(), new_elim: Set[Cell] = frozenset(),
                       new_queens: Sequence[Cell] = ()) -> Image.Image:
    base, scale = _board_image(img_bgr, board, side)
    over = Image.new("RGBA", base.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(over)
    n = board.n
    cell_px = side / n
    all_cells = {(r, c) for r in range(n) for c in range(n)}
    cand = all_cells if candidates is None else set(candidates)
    qset = set(queens)

    # cells already ruled out before this step: grey wash + small x
    for cell in all_cells - cand - qset - set(new_elim):
        box = _cell_box(board, *cell, scale)
        d.rectangle(box, fill=(255, 255, 255, 120))
        _x(d, box, (90, 90, 90, 200), frac=0.12, width=max(2, int(cell_px / 30)))
    # ruled out in this step: red tint + red x
    for cell in new_elim:
        box = _cell_box(board, *cell, scale)
        d.rectangle(box, fill=RED + (55,))
        _x(d, box, RED + (255,), frac=0.2, width=max(3, int(cell_px / 16)))
    base = Image.alpha_composite(base, over)
    d = ImageDraw.Draw(base)

    if cause:
        _outline_cells(d, board, set(cause), scale, ACCENT, max(5, int(cell_px / 9)))
    for q in qset:
        box = _cell_box(board, *q, scale)
        if q in new_queens:
            x0, y0, x1, y1 = box
            m = cell_px * 0.08
            d.ellipse((x0 + m, y0 + m, x1 - m, y1 - m), outline=GREEN, width=max(4, int(cell_px / 12)))
        _crown(d, box)
    return base.convert("RGB")


# ----------------------------------------------------------------------------
def _wrap(draw: ImageDraw.ImageDraw, text: str, font, width_px: int) -> List[str]:
    lines: List[str] = []
    for para in text.split("\n"):
        words, cur = para.split(), ""
        for w in words:
            t = (cur + " " + w).strip()
            if draw.textlength(t, font=font) <= width_px:
                cur = t
            else:
                if cur:
                    lines.append(cur)
                cur = w
        lines.append(cur)
    return lines


def _slide(board_img: Optional[Image.Image], header: str, title: str, body: str,
           footer: str, title_size: int = 46, body_size: int = 36,
           board_top: int = 150) -> Image.Image:
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    d.text((60, 52), header, font=_font(28, True), fill=MUTED)
    y = 100
    if board_img is not None:
        bx = (W - board_img.width) // 2
        im.paste(board_img, (bx, board_top))
        y = board_top + board_img.height + 36
    tf = _font(title_size, True)
    for line in _wrap(d, title, tf, W - 120):
        d.text((60, y), line, font=tf, fill=INK)
        y += int(title_size * 1.25)
    y += 8
    bf = _font(body_size)
    for line in _wrap(d, body, bf, W - 120):
        d.text((60, y), line, font=bf, fill=INK)
        y += int(body_size * 1.35)
    d.text((60, H - 64), footer, font=_font(24), fill=MUTED)
    return im


def group_for_carousel(steps: List[Step]) -> List[List[Step]]:
    """Merge runs of 2+ consecutive 'last cell' placements into one slide."""
    groups: List[List[Step]] = []
    for s in steps:
        simple = s.rule in ("last_in_region", "last_in_line")
        if simple and groups and all(g.rule in ("last_in_region", "last_in_line") for g in groups[-1]):
            groups[-1].append(s)
        else:
            groups.append([s])
    return groups


def build(img_bgr: np.ndarray, board: Board, steps: List[Step], out_dir: Path,
          lang: str = "en") -> Tuple[List[Path], Path]:
    T = TEXT[lang]
    out_dir.mkdir(parents=True, exist_ok=True)
    side = 780
    n_q = board.n
    pngs: List[Path] = []

    # full-detail frames: one per step
    prev_cand = {(r, c) for r in range(board.n) for c in range(board.n)}
    prev_queens: Tuple[Cell, ...] = ()
    frames: List[Tuple[Step, Set[Cell], Tuple[Cell, ...]]] = []
    for s in steps:
        frames.append((s, prev_cand, prev_queens))
        prev_cand, prev_queens = set(s.candidates_after), s.queens_after

    def step_image(s: Step, cand_before, queens_before, new_queens=()):
        return render_board_state(
            img_bgr, board, side,
            queens=s.queens_after, candidates=set(s.candidates_after) | set(s.eliminated),
            cause=set(s.cause), new_elim=set(s.eliminated) - set(s.queens_after),
            new_queens=new_queens or ((s.placed,) if s.placed else ()),
        )

    for i, (s, cb, qb) in enumerate(frames, 1):
        bimg = step_image(s, cb, qb)
        sl = _slide(bimg, T["step"].format(i=i, n=len(steps)), RULE_TITLES[lang][s.rule],
                    s.text, T["legend"])
        p = out_dir / f"step_{i:02d}.png"
        sl.save(p)
        pngs.append(p)

    # carousel: cover + grouped steps + final
    slides: List[Image.Image] = []
    groups = group_for_carousel(steps)
    cover_board = render_board_state(img_bgr, board, 740)
    slides.append(_slide(cover_board, "LinkedIn Queens", T["cover_title"],
                         T["cover_sub"].format(n=len(groups)) + "\n\n" + T["rules"],
                         REPO, title_size=54, body_size=32, board_top=120))
    for gi, g in enumerate(groups, 1):
        header = T["step"].format(i=gi, n=len(groups))
        if len(g) == 1:
            s = g[0]
            slides.append(_slide(step_image(s, None, None), header,
                                 RULE_TITLES[lang][s.rule], s.text, T["legend"]))
        else:
            last = g[-1]
            placed = tuple(s.placed for s in g if s.placed)
            elim: Set[Cell] = set().union(*(s.eliminated for s in g)) - set(last.queens_after)
            bimg = render_board_state(img_bgr, board, side, queens=last.queens_after,
                                      candidates=set(last.candidates_after) | elim,
                                      new_elim=elim, new_queens=placed)
            from .explain import _cell, _join
            cells = _join([_cell(q, lang) for q in placed], lang)
            slides.append(_slide(bimg, header, T["falls_title"],
                                 T["falls"].format(cells=cells), T["legend"]))
    final = render_board_state(img_bgr, board, 740, queens=steps[-1].queens_after if steps else (),
                               candidates=set())
    guessed = any(s.rule == "guess" for s in steps)
    end_sub = T["end_sub"].format(q=n_q, n=len(groups))
    if guessed:
        end_sub = end_sub.replace(", no guessing.", ".").replace(", без налучкване.", ".")
    slides.append(_slide(final, "LinkedIn Queens", T["end_title"],
                         end_sub + "\n\n" + T["end_cta"] + "\n" + REPO, "",
                         title_size=54, body_size=32, board_top=120))
    pdf = out_dir / "carousel.pdf"
    slides[0].save(pdf, save_all=True, append_images=slides[1:], resolution=150)
    for i, sl in enumerate(slides):
        sl.save(out_dir / f"carousel_{i:02d}.png")
    return pngs, pdf
