---
name: add-notebook
description: Add or update an example notebook in spectraldiffx's docs — a jupytext percent-format .py file in docs/notebooks/ (never .ipynb), figures saved under docs/images/<notebook>/ and linked from markdown cells because the docs build converts the notebooks unexecuted, an "Examples" entry in docs/myst.yml, and a docs build. Use when asked to write, extend, re-run or fix a tutorial, demo or example notebook.
---

# Add or update a notebook

Notebooks here follow a different rule from the other GeoML repos: the
committed source is the jupytext **`.py`** file, and `.ipynb` files are
forbidden (`.gitignore`, the `forbid-ipynb` pre-commit hook).
`scripts/build_docs.py` converts the `.py` **without executing it**, so figures cannot come from cell
outputs: each one is saved to a committed PNG and linked from a markdown
cell.

## 1. Plan it

- One question per notebook; read the existing ones in `docs/notebooks/` and the
  "Examples" part of `docs/myst.yml` so you extend rather than duplicate (1-D /
  2-D differentiation, eigenfunctions, solver comparison, mixed and
  inhomogeneous BCs, PS vs FD2 eigenvalues, capacitance, QG, KdV,
  Navier–Stokes).
- Use the public API the way a user would (`from spectraldiffx import …` or
  `import spectraldiffx as sdx`); no `_src` imports.

## 2. Write `docs/notebooks/<name>.py`

- Jupytext percent format with the same header as the others (copy it from
  `docs/notebooks/demo_1d.py`), `# %% [markdown]` and `# %%` cells; first
  markdown cell: a `#` title and what the notebook shows.
- Setup cell, as in the existing notebooks:

  ```python
  from pathlib import Path

  import jax
  import matplotlib
  import matplotlib.pyplot as plt

  matplotlib.use("Agg")
  jax.config.update("jax_enable_x64", True)

  IMG_DIR = Path(__file__).resolve().parent.parent / "images" / "<name>"
  IMG_DIR.mkdir(parents=True, exist_ok=True)
  ```

- Each figure: `fig.savefig(IMG_DIR / "<figure>.png", dpi=150,
  bbox_inches="tight")`, `plt.show()`, then a markdown cell
  `# ![<alt text>](../images/<name>/<figure>.png)`, relative to the notebook
  file.
- Math in markdown cells as LaTeX (`$…$`, `$$…$$`).
- Deterministic: no randomness, or a seeded `np.random.default_rng(seed)`.

## 3. Run it and commit the figures

```bash
uv run --group examples python docs/notebooks/<name>.py         # writes docs/images/<name>/*.png
git add docs/notebooks/<name>.py docs/images/<name>/
```

`.gitignore` ignores `*.png` except under `docs/images/`, so check
`git status` shows the new figures. Keep them small (`dpi=150`, a few
figures; the `check-added-large-files` pre-commit hook rejects big files).

## 4. Wire it in and verify

- Add it under "Examples" in the `toc` of `docs/myst.yml`, as
  `notebooks/<name>.ipynb` with a title: the build writes that `.ipynb` from
  the `.py`, and it is gitignored.
- ruff excludes `docs/`, so lint does not cover it: keep code cells
  readable at 88 characters.
- `uv run poe docs` builds the site and fails on a link or an image that
  does not resolve. Open the page with `uv run poe docs-serve`.
