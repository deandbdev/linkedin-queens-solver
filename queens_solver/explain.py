"""Explain a Queens solution the way a human would solve it.

The CSP solver in solver.py finds the answer by search.  This module finds
it by *deduction only*, one human-readable step at a time, and records for
every step

  * the rule that was used,
  * the cells that *cause* the deduction (what to look at),
  * the cells that are crossed out and/or the queen that is placed,
  * a one-sentence explanation (English or Bulgarian).

Rules are tried from the easiest to verify to the hardest, so every step
uses the simplest argument available at that moment:

  1. last cell of a region                  -> place queen
  2. last cell of a row / column            -> place queen
  3. region confined to one row/col         -> cross out the rest of that line
  4. row/col that only one region can fill  -> cross out that region elsewhere
  5. k regions confined to k rows/cols      -> cross out everything else there
  6. k rows/cols fillable only by k regions -> cross those regions out elsewhere
  7. a cell that would wipe out a whole region / row / column -> cross it out
  8. (fallback) nothing logical left        -> place a queen from the solution
     and say honestly that this step needs trial and error.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from typing import Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

from .solver import QueensPuzzle

Cell = Tuple[int, int]

RULE_TITLES = {
    "en": {
        "last_in_region": "Last cell of a region",
        "last_in_line": "Last cell of a row/column",
        "region_in_line": "Region locked in one line",
        "line_one_region": "Line owned by one region",
        "wipes_out": "Would wipe out a whole region",
        "regions_in_lines": "Regions locked in lines",
        "lines_by_regions": "Lines owned by regions",
        "guess": "Trial and error",
    },
    "bg": {
        "last_in_region": "Последна клетка в регион",
        "last_in_line": "Последна клетка в ред/колона",
        "region_in_line": "Регион, затворен в една линия",
        "line_one_region": "Линия, която само един регион може да запълни",
        "wipes_out": "Корона тук би изтрила цял регион",
        "regions_in_lines": "Региони, затворени в линии",
        "lines_by_regions": "Линии, запълнени само от определени региони",
        "guess": "Проба и грешка",
    },
}


@dataclass
class Step:
    rule: str
    text: str
    cause: FrozenSet[Cell]
    eliminated: FrozenSet[Cell]
    placed: Optional[Cell] = None
    # state *after* the step, for rendering
    queens_after: Tuple[Cell, ...] = ()
    candidates_after: FrozenSet[Cell] = frozenset()


# ----------------------------------------------------------------------------
# region colour names
# ----------------------------------------------------------------------------
_EN = ["red", "orange", "yellow", "green", "teal", "blue", "purple", "pink", "grey", "beige"]
_BG = {
    "red": ("червен", "червения"),
    "orange": ("оранжев", "оранжевия"),
    "yellow": ("жълт", "жълтия"),
    "green": ("зелен", "зеления"),
    "teal": ("тюркоазен", "тюркоазения"),
    "blue": ("син", "синия"),
    "purple": ("лилав", "лилавия"),
    "pink": ("розов", "розовия"),
    "grey": ("сив", "сивия"),
    "beige": ("бежов", "бежовия"),
}


def _base_colour_name(lab_cv: Sequence[float]) -> str:
    bgr = cv2.cvtColor(np.uint8([[np.clip(lab_cv, 0, 255)]]), cv2.COLOR_LAB2BGR)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV_FULL)[0, 0].astype(float)
    h, s, v = hsv[0] * 360 / 255, hsv[1] / 255, hsv[2] / 255
    if s < 0.10:
        return "grey"
    if s < 0.30 and 20 <= h < 70:
        return "beige"
    if h < 15 or h >= 345:
        return "red"
    if h < 40:
        return "orange"
    if h < 72:
        return "yellow"
    if h < 160:
        return "green"
    if h < 195:
        return "teal"
    if h < 250:
        return "blue"
    if h < 295:
        return "purple"
    return "pink"


def colour_names(centroids_lab: np.ndarray, lang: str = "en") -> List[Tuple[str, str]]:
    """Return (nominative, definite) names per region, e.g. ('blue', 'the blue')
    or ('син', 'синия'). Duplicates get light/dark or a number."""
    base = [_base_colour_name(c) for c in centroids_lab]
    out: List[Tuple[str, str]] = [("", "")] * len(base)
    for name in set(base):
        idx = [i for i, b in enumerate(base) if b == name]
        idx.sort(key=lambda i: -centroids_lab[i][0])  # lightest first
        for rank, i in enumerate(idx):
            if lang == "bg":
                nom, defin = _BG[name]
                if len(idx) == 2:
                    pre = "светло" if rank == 0 else "тъмно"
                    nom, defin = pre + nom, pre + defin
                elif len(idx) > 2:
                    nom, defin = f"{nom} {rank + 1}", f"{defin} {rank + 1}"
                out[i] = (nom, defin)
            else:
                nm = name
                if len(idx) == 2:
                    nm = ("light " if rank == 0 else "dark ") + name
                elif len(idx) > 2:
                    nm = f"{name} {rank + 1}"
                out[i] = (nm, "the " + nm)
    return out


def letter_names(n: int, lang: str = "en") -> List[Tuple[str, str]]:
    L = "ABCDEFGHIJKLMNOP"
    if lang == "bg":
        return [(f"регион {L[i]}", f"регион {L[i]}") for i in range(n)]
    return [(f"region {L[i]}", f"region {L[i]}") for i in range(n)]


# ----------------------------------------------------------------------------
# text templates
# ----------------------------------------------------------------------------
def _cell(c: Cell, lang: str) -> str:
    r, k = c[0] + 1, c[1] + 1
    return f"ред {r}, колона {k}" if lang == "bg" else f"row {r}, column {k}"


def _lines(axis: int, idx: Sequence[int], lang: str) -> str:
    nums = _join([str(i + 1) for i in sorted(idx)], lang)
    many = len(idx) > 1
    if lang == "bg":
        word = ("редове" if many else "ред") if axis == 0 else ("колони" if many else "колона")
    else:
        word = ("rows" if many else "row") if axis == 0 else ("columns" if many else "column")
    return f"{word} {nums}"


def _join(items: List[str], lang: str) -> str:
    if len(items) == 1:
        return items[0]
    sep = " и " if lang == "bg" else " and "
    return ", ".join(items[:-1]) + sep + items[-1]


# ----------------------------------------------------------------------------
# engine
# ----------------------------------------------------------------------------
class Explainer:
    def __init__(self, regions: List[List[int]], names: Optional[List[Tuple[str, str]]] = None,
                 lang: str = "en", max_group: int = 4):
        self.puzzle = QueensPuzzle(regions)
        self.n = self.puzzle.n
        self.reg = self.puzzle.regions
        self.lang = lang
        self.names = names or letter_names(self.n, lang)
        self.max_group = max_group
        self.cand: Set[Cell] = {(r, c) for r in range(self.n) for c in range(self.n)}
        self.queens: List[Cell] = []
        self.solution = set(self.puzzle.solve() or [])

    # --- helpers --------------------------------------------------------
    def region_cells(self, k: int) -> Set[Cell]:
        return {x for x in self.cand if self.reg[x[0]][x[1]] == k}

    def open_regions(self) -> List[int]:
        done = {self.reg[r][c] for r, c in self.queens}
        return [k for k in range(self.n) if k not in done]

    def open_lines(self, axis: int) -> List[int]:
        done = {q[axis] for q in self.queens}
        return [i for i in range(self.n) if i not in done]

    def attacks(self, q: Cell) -> Set[Cell]:
        r, c = q
        k = self.reg[r][c]
        return {
            x for x in self.cand
            if x != q and (x[0] == r or x[1] == c or self.reg[x[0]][x[1]] == k
                           or (abs(x[0] - r) <= 1 and abs(x[1] - c) <= 1))
        }

    def all_region_cells(self, k: int) -> Set[Cell]:
        return {(r, c) for r in range(self.n) for c in range(self.n) if self.reg[r][c] == k}

    def line_cells(self, axis: int, i: int) -> Set[Cell]:
        return {(i, c) if axis == 0 else (c, i) for c in range(self.n)}

    def nm(self, k: int, definite: bool = False) -> str:
        return self.names[k][1 if definite else 0]

    def _commit(self, rule: str, text: str, cause: Set[Cell], elim: Set[Cell],
                placed: Optional[Cell] = None) -> Step:
        if placed is not None:
            elim = elim | self.attacks(placed)
            self.queens.append(placed)
            self.cand.discard(placed)
        self.cand -= elim
        return Step(rule, text, frozenset(cause), frozenset(elim), placed,
                    tuple(self.queens), frozenset(self.cand))

    # --- rules ------------------------------------------------------------
    def r_last_in_region(self) -> Optional[Step]:
        for k in self.open_regions():
            cs = self.region_cells(k)
            if len(cs) == 1:
                q = next(iter(cs))
                if self.lang == "bg":
                    t = (f"В {self.nm(k, True)} регион остава само една свободна клетка, "
                         f"затова короната е на {_cell(q, 'bg')}. Зачертаваме нейния ред, "
                         f"колона, регион и съседните клетки.")
                else:
                    t = (f"Only one free cell is left in {self.nm(k, True)} region, so its "
                         f"queen goes to {_cell(q, 'en')}. Cross out its row, column, "
                         f"region and the neighbouring cells.")
                return self._commit("last_in_region", t, self.all_region_cells(k), set(), q)
        return None

    def r_last_in_line(self) -> Optional[Step]:
        for axis in (0, 1):
            for i in self.open_lines(axis):
                cs = {x for x in self.cand if x[axis] == i}
                if len(cs) == 1:
                    q = next(iter(cs))
                    if self.lang == "bg":
                        t = (f"На {_lines(axis, [i], 'bg')} има само една свободна клетка, "
                             f"затова короната е на {_cell(q, 'bg')}.")
                    else:
                        t = (f"{_lines(axis, [i], 'en').capitalize()} has only one free cell "
                             f"left, so the queen goes to {_cell(q, 'en')}.")
                    return self._commit("last_in_line", t, self.line_cells(axis, i), set(), q)
        return None

    def _regions_in_one_line(self) -> Optional[Step]:
        """Batched size-1 case: every region locked in a single row (or column)."""
        for axis in (0, 1):
            found = []  # (region, line)
            elim: Set[Cell] = set()
            for k in self.open_regions():
                cells = self.region_cells(k)
                lines = {x[axis] for x in cells}
                if len(lines) == 1:
                    ln = next(iter(lines))
                    e = {x for x in self.cand if x[axis] == ln and self.reg[x[0]][x[1]] != k}
                    if e:
                        found.append((k, ln))
                        elim |= e
            if not found:
                continue
            cause = set().union(*(self.all_region_cells(k) for k, _ in found))
            if len(found) == 1:
                k, ln = found[0]
                lt = _lines(axis, [ln], self.lang)
                if self.lang == "bg":
                    t = (f"Всички свободни клетки на {self.nm(k, True)} регион са на {lt}. "
                         f"Короната му ще е там, значи другите клетки на {lt} отпадат.")
                else:
                    t = (f"All free cells of {self.nm(k, True)} region are in {lt}. Its "
                         f"queen must be there, so every other cell in {lt} is out.")
            else:
                pairs = [f"{self.nm(k)} → {_lines(axis, [ln], self.lang)}" for k, ln in found]
                if self.lang == "bg":
                    t = (f"Някои региони са затворени в една линия ({'; '.join(pairs)}). "
                         f"Короната на всеки е в своята линия, затова другите клетки там отпадат.")
                else:
                    t = (f"Some regions are locked in a single line ({'; '.join(pairs)}). "
                         f"Each one's queen must be in that line, so the other cells there are out.")
            return self._commit("region_in_line", t, cause, elim)
        return None

    def _regions_in_lines(self, size: int) -> Optional[Step]:
        regs = self.open_regions()
        for axis in (0, 1):
            for combo in combinations(regs, size):
                cells = set().union(*(self.region_cells(k) for k in combo))
                lines = {x[axis] for x in cells}
                if len(lines) != size:
                    continue
                elim = {x for x in self.cand if x[axis] in lines
                        and self.reg[x[0]][x[1]] not in combo}
                if not elim:
                    continue
                cause = set().union(*(self.all_region_cells(k) for k in combo))
                ln = _lines(axis, list(lines), self.lang)
                if size == 1:
                    k = combo[0]
                    rule = "region_in_line"
                    if self.lang == "bg":
                        t = (f"Всички свободни клетки на {self.nm(k, True)} регион са на {ln}. "
                             f"Короната му ще е там, значи другите клетки на {ln} отпадат.")
                    else:
                        t = (f"All free cells of {self.nm(k, True)} region are in {ln}. Its "
                             f"queen must be there, so every other cell in {ln} is out.")
                else:
                    rule = "regions_in_lines"
                    rn = _join([self.nm(k) for k in combo], self.lang)
                    if self.lang == "bg":
                        t = (f"Регионите {rn} са изцяло в {ln}: {size} региона в {size} линии. "
                             f"Значи всички корони в тези линии са техни и другите региони "
                             f"нямат място там.")
                    else:
                        t = (f"The {rn} regions fit entirely inside {ln}: {size} regions in "
                             f"{size} lines. So those lines' queens all belong to them, and "
                             f"no other region can use these lines.")
                return self._commit(rule, t, cause, elim)
        return None

    def _lines_by_regions(self, size: int) -> Optional[Step]:
        for axis in (0, 1):
            for lines in combinations(self.open_lines(axis), size):
                cells = {x for x in self.cand if x[axis] in lines}
                regs = {self.reg[x[0]][x[1]] for x in cells}
                if len(regs) != size:
                    continue
                elim = {x for x in self.cand if self.reg[x[0]][x[1]] in regs
                        and x[axis] not in lines}
                if not elim:
                    continue
                cause = set().union(*(self.line_cells(axis, i) for i in lines))
                ln = _lines(axis, list(lines), self.lang)
                rn = _join([self.nm(k) for k in sorted(regs)], self.lang)
                if size == 1:
                    rule = "line_one_region"
                    k = next(iter(regs))
                    if self.lang == "bg":
                        t = (f"Всички свободни клетки на {ln} са в {self.nm(k, True)} регион. "
                             f"Значи короната на {self.nm(k, True)} регион е на {ln}, а "
                             f"останалите му клетки отпадат.")
                    else:
                        t = (f"Every free cell of {ln} belongs to {self.nm(k, True)} region. "
                             f"So that region's queen is in {ln}, and its other cells are out.")
                else:
                    rule = "lines_by_regions"
                    if self.lang == "bg":
                        t = (f"Свободните клетки на {ln} са само в регионите {rn}. "
                             f"{size} линии и {size} региона: короните на тези региони са "
                             f"тук, затова другите им клетки отпадат.")
                    else:
                        t = (f"The free cells of {ln} belong only to the {rn} regions. "
                             f"{size} lines, {size} regions: those regions' queens are here, "
                             f"so their other cells are out.")
                return self._commit(rule, t, cause, elim)
        return None

    def r_wipes_out(self) -> Optional[Step]:
        """Cells that would wipe out a whole region (one region per step)."""
        killers: Set[Cell] = set()
        victims: List[int] = []
        cause: Set[Cell] = set()
        for k in self.open_regions():
            target = self.region_cells(k)
            ks = {x for x in self.cand if self.reg[x[0]][x[1]] != k
                  and x not in killers and target <= self.attacks(x)}
            if ks:
                killers |= ks
                victims.append(k)
                cause |= target
                break  # one region per step: easier to follow on a slide
        if killers:
            many = len(killers) > 1
            if self.lang == "bg":
                rn = _join([self.nm(k, True) for k in victims], "bg")
                t = (f"Корона в {'отбелязаните клетки' if many else 'отбелязаната клетка'} би "
                     f"зачертала всички свободни клетки на {rn} регион"
                     f"{'и' if len(victims) > 1 else ''} и той щеше да остане без корона. "
                     f"Затова отпада{'т' if many else ''}.")
                if len(victims) > 1:
                    t = t.replace(" и той щеше", " и някой от тях щеше")
            else:
                rn = ("the " + _join([self.nm(k) for k in victims], "en")) if len(victims) > 1 \
                    else self.nm(victims[0], True)
                t = (f"A queen in {'the marked cells' if many else 'the marked cell'} would cross "
                     f"out every free cell of {rn} region{'s' if len(victims) > 1 else ''}, "
                     f"leaving {'one of them' if len(victims) > 1 else 'it'} no place for a "
                     f"queen. So {'they are' if many else 'it is'} out.")
            return self._commit("wipes_out", t, cause, killers)
        for axis in (0, 1):
            for i in self.open_lines(axis):
                target = {x for x in self.cand if x[axis] == i}
                ks = {x for x in self.cand if x[axis] != i and target <= self.attacks(x)}
                if ks:
                    ln = _lines(axis, [i], self.lang)
                    if self.lang == "bg":
                        t = (f"Корона в отбелязаното би зачертала всички свободни клетки на "
                             f"{ln}, а там също трябва да има корона. Затова отпада.")
                    else:
                        t = (f"A queen in the marked cells would cross out every free cell of "
                             f"{ln}, which also needs a queen. So they are out.")
                    return self._commit("wipes_out", t, target, ks)
        return None

    def r_guess(self) -> Optional[Step]:
        regs = self.open_regions()
        if not regs or not self.solution:
            return None
        k = min(regs, key=lambda k: len(self.region_cells(k)))
        q = next(x for x in self.region_cells(k) if x in self.solution)
        if self.lang == "bg":
            t = (f"Простите правила не стигат. Пробвай корона на {_cell(q, 'bg')} в "
                 f"{self.nm(k, True)} регион: само с нея пъзелът се решава докрай.")
        else:
            t = (f"No simple rule applies here. Try a queen at {_cell(q, 'en')} in "
                 f"{self.nm(k, True)} region: it is the only choice that leads to a solution.")
        return self._commit("guess", t, self.all_region_cells(k), set(), q)

    # --- driver -------------------------------------------------------------
    def steps(self) -> List[Step]:
        out: List[Step] = []
        # Order = what a reader finds easiest to *verify on the picture*.
        # Group arguments ("4 regions live in 4 rows") come before the
        # "imagine a queen here" argument, because they are visible at a
        # glance and usually remove many cells at once.
        rules = [self.r_last_in_region, self.r_last_in_line,
                 self._regions_in_one_line, lambda: self._lines_by_regions(1)]
        for size in range(2, self.max_group + 1):
            rules.append(lambda s=size: self._regions_in_lines(s))
            rules.append(lambda s=size: self._lines_by_regions(s))
        rules += [self.r_wipes_out, self.r_guess]
        while len(self.queens) < self.n:
            for rule in rules:
                st = rule()
                if st is not None:
                    out.append(st)
                    break
            else:
                break
        return out


def explain(regions: List[List[int]], names=None, lang: str = "en") -> List[Step]:
    return Explainer(regions, names, lang).steps()
