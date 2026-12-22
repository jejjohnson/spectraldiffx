---
paths:
  - "docs/**"
  - "README.md"
  - "mkdocs.yml"
---

# Docs

## Documentation

Two tools build one site: mystmd builds the prose (`docs/myst.yml`), and
Zensical with mkdocstrings (numpy style) builds the API reference from
`docs/api/` (`mkdocs.yml`), served at `/reference/`. `docs/README.md`
explains the split. `docs.yml` builds the site and checks every link on each
PR; `pages.yml` deploys it on every push to `main`
(<https://jejjohnson.github.io/spectraldiffx/>).

- **Pages**: guides (`docs/*_guide.md`), theory (`docs/theory/`), and the
  API reference (`docs/api/<family>/<page>.md`, one
  `::: spectraldiffx.<Name>` per public name). Every `python` fence in
  `README.md`, `docs/*.md` and `docs/theory/*.md` runs in
  `tests/test_docs.py`, so make examples self-contained per page; use a
  `text` fence for anything that is not runnable. A prose page is built only
  once it is in the `toc` of `docs/myst.yml`.
- **MyST syntax** in the prose: `:::{note} Title`, never `!!! note`, which
  MyST prints as plain text. Link to an API object with
  ``[`dct`](xref:api#spectraldiffx.dct)``.
- **Notebooks** live in `docs/notebooks/` as **jupytext percent-format `.py`
  files only**: `.ipynb` files are gitignored and rejected by the
  `forbid-ipynb` pre-commit hook. `scripts/build_docs.py` converts them
  **without executing**, so each figure is written with `fig.savefig` to
  `docs/images/<notebook>/` (committed) and shown in the next markdown cell
  with `![…](../images/<notebook>/<figure>.png)`. Add a new notebook to the
  "Examples" part of the `toc`, as `notebooks/<name>.ipynb`.
- `uv run poe docs` must pass after any change to docstrings or `docs/`.
