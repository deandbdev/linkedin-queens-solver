# LinkedIn Queens Solver

Solves LinkedIn's daily **Queens** puzzle from a screenshot.

Take a screenshot, and the tool finds the board, reads the coloured regions,
solves the puzzle and draws the crowns back onto your image. It can also
**explain the solution step by step, without guessing**, as images ready for a
LinkedIn carousel post. It **never touches
LinkedIn**: no browser extension, no scraping, no automated clicks. It only
works with an image file or the clipboard.

<p align="center">
  <img src="samples/real_8x8_light_solved.png" width="420" alt="Solved real LinkedIn Queens board">
</p>

## Quick start

```bash
pip install -r requirements.txt

python -m queens_solver screenshot.png           # writes screenshot_solved.png
python -m queens_solver --clipboard --show       # Win+Shift+S first, then this
```

Or install it as a command:

```bash
pip install -e .
queens-solver screenshot.png
```

| Option | Meaning |
|---|---|
| `--clipboard` | read the screenshot from the clipboard instead of a file |
| `--show` | open the solved image when done |
| `--out PATH` | where to save the result (default `<image>_solved.png`) |
| `--n N` | force the grid size if auto-detection gets it wrong |
| `--debug` | print the regions exactly as they were read |
| `--explain` | step-by-step explanation: PNG per step + PDF carousel + `steps.md` |
| `--lang en\|bg` | language of the explanation (English or Bulgarian) |

Example output:

```
Board at x=35 y=52 size=515x515, grid 8x8
a a a a a b ♛ a
a a ♛ a a b a a
♛ c c a a b b a
c d c ♛ a a a a
e d d d f ♛ g a
e ♛ e h h f g a
e e e h f f g ♛
e e e h ♛ g g g
detect 177 ms | regions 108 ms | solve 0.2 ms (16 nodes, 7 backtracks)
```

## Explain mode (v2)

```bash
python -m queens_solver screenshot.png --explain            # English
python -m queens_solver screenshot.png --explain --lang bg  # Bulgarian
```

The solver answers *what*. Explain mode answers **why**, the way a person
would reason about the board:

<p align="center">
  <img src="docs/explain_preview.png" alt="Step-by-step explanation slides">
</p>

Every slide shows the board after the step:
**blue outline** = what to look at (the cause), **red ×** = cells ruled out
in this step, **green ring** = the queen placed in this step.

It writes, into `<image>_explain/`:
- `step_01.png …`: one image per logical step;
- `carousel.pdf`: a 1080×1350 slide deck (cover, steps, solved board) for a
  LinkedIn document post. Consecutive "last cell" placements are merged into
  one slide so the deck stays short;
- `steps.md`: the same explanation as text.

### Deduction rules

The explainer does **not** look at the solver's answer while deducing. It
applies rules from the easiest to verify to the hardest, and every step uses
the simplest rule available at that moment:

| # | Rule | Effect |
|---|---|---|
| 1 | Last free cell of a region | place a queen |
| 2 | Last free cell of a row/column | place a queen |
| 3 | Region locked in one row/column | other cells of that line are out |
| 4 | Row/column that only one region can fill | that region's other cells are out |
| 5 | *k* regions locked in *k* rows/columns | other regions are out of those lines |
| 6 | *k* rows/columns fillable by only *k* regions | those regions are out elsewhere |
| 7 | A queen here would wipe out a whole region/line | the cell is out |
| 8 | Nothing applies | trial and error, labelled honestly as such |

Rules 5–6 are the pigeonhole principle. They are the "invisible" first move
on boards that have no 1- or 2-cell region to start from.

The tests check that every step is **sound**: on generated puzzles with a
unique solution, no step ever removes a cell of the solution, the steps end
exactly at the solver's answer, and rule 8 is never needed.

## The rules

Place one queen (crown) in every **row**, every **column** and every **coloured
region**. No two queens may **touch**, not even diagonally.

## How it works

```
screenshot ─► locate board ─► estimate N ─► cell colours ─► segment regions ─► CSP solve ─► overlay
```

| Stage | File | Idea |
|---|---|---|
| Board location | `vision/board.py` | colour mask → open/close → largest square, then snap to the thick outer border |
| Grid size N | `vision/board.py` | two independent cues: grid-line contrast + cell colour homogeneity |
| Cell colour | `vision/regions.py` | median Lab colour of four corner patches (the centre is skipped) |
| Regions | `vision/regions.py` | Kruskal minimum spanning forest on the cell grid, stopped at N trees |
| Solver | `solver.py` | backtracking CSP with MRV + forward checking |
| Overlay | `render.py` | draws crowns on the original screenshot |
| Explanation | `explain.py` | rule-based deduction engine, cause/effect per step, EN/BG text |
| Slides | `carousel.py` | step images + LinkedIn PDF carousel |

## Engineering notes: the hard parts

The solver was the easy part. Reading the screenshot reliably was the hard part.
Each item below is a failure that showed up in the stress test (29 of 84 cases
failed at first) and the fix for it.

**1. Finding the board among the UI.** Cells are pastel, the page is white/grey
(or near-black in dark mode). Grey regions sit close to the page colour, so the
mask also uses *distance from the background colour*, which is estimated as the
most frequent colour in the image. Opening before closing stops anti-aliased text
under the board from being chained onto it.

**2. Exact board edges.** The colour mask is only approximate: JPEG halos make it
a few pixels too big, and a pale region on the edge makes it a whole cell too
small. Each edge is snapped to the centre of the nearest *dark run that spans
most of the side*, which is the outer border.

**3. Is it 8×8 or 4×4?** Nothing in the image states the grid size (Queens
uses 5×5 up to 11×11). Grid-line contrast alone picks N/2 on down-scaled
screenshots, because the 1-px inner lines fade while the thick region borders
survive. A second cue fixes this. Every candidate cell must be one flat colour.
N/2 "cells" straddle several regions, and 2N fails the line test. The smallest N
that passes both tests wins.

**4. Two greens that look the same.** LinkedIn uses close pastels, and JPEG
artefacts around a player's X mark shift a cell's colour about as much as the
gap between two greens. Three changes:
- sample colour at the cell **corners**, where marks and crowns are never drawn;
- compare cells only to their **neighbours** (Kruskal on the grid graph). Two
  non-touching regions with the same colour still separate, and we stop at
  exactly N components;
- add **border thickness** as a colour-independent cue: region borders are
  thick lines, in-region lines are thin.

The ratio between the first rejected and the last accepted Kruskal edge is
reported as a confidence score. The CLI warns when it is low.

**5. Solving.** Variables are regions, and the domain is the free cells.
Branching on the region with the fewest candidates (MRV) plus forward checking
solves 11×11 boards in under a millisecond.

## Testing

```bash
pip install -e ".[dev]"
python -m pytest -q
```

- **Synthetic boards:** `synth.py` renders LinkedIn-like boards with known
  regions: UI noise around them, X marks, light/dark themes and a deliberately
  confusable palette. Every size from 5×5 to 11×11 is scaled (0.6× / 1.0× /
  1.3×) and compressed to JPEG q60, then the whole pipeline must recover the
  exact partition and a valid solution.
- **Real screenshots:** `samples/` holds real LinkedIn screenshots, and their
  regions are transcribed by hand in `tests/test_queens.py`. Every new
  screenshot becomes a regression test.

## Project layout

```
queens_solver/
  cli.py            command line interface
  solver.py         CSP solver (MRV + forward checking)
  render.py         draws the solution on the screenshot
  explain.py        human-style deduction engine (step by step, EN/BG)
  carousel.py       step images + 1080x1350 PDF carousel
  synth.py          synthetic board generator for tests
  vision/
    board.py        board location + grid size estimation
    regions.py      cell colours, border thickness, Kruskal segmentation
tests/
  test_queens.py    vision + solver
  test_explain.py   soundness of every explanation step, carousel output
samples/            real screenshots used as regression tests
```

## Roadmap

- [x] Detection, segmentation, solver, overlay
- [x] First real screenshot (8×8, light theme) passes
- [ ] More real screenshots: dark theme, 10×10+, phone screenshots
- [x] Explain mode: step-by-step deduction with highlighted cause/effect, EN/BG
- [x] LinkedIn PDF carousel export
- [ ] Hint mode: show only the next step, not the full answer
- [ ] Android version (share a screenshot to the app, same pipeline)

## Fair play

This is a learning and engineering project. Use it to check your reasoning or
to study how the puzzles are built, not to post fake times on the leaderboard.

Not affiliated with, endorsed by or connected to LinkedIn. "LinkedIn" and
"Queens" are used only to describe what the tool works with.
