# AGENTS.md

Standing instructions for **every** coding agent working in this repository
(Claude Code, Copilot, Codex, Gemini, …). This is the single source of truth:
`CLAUDE.md` and `.github/copilot-instructions.md` point here. Rules that matter only for some files are in `.claude/rules/`: see "Rules by path".

## What this repo is

spectraldiffx is pseudospectral differentiation, filtering, spectral
transforms and elliptic (Poisson / Helmholtz) solvers in JAX, on Fourier,
Chebyshev and spherical-harmonic bases, in 1-D, 2-D and 3-D. Everything is
an Equinox module or a pure function, so it runs under `jit`, `vmap` and
`grad`. finitevolX builds on it (it re-exports the elliptic solvers, the
eigenvalue helpers, the DCT / DST transforms and the capacitance solver), so
**spectraldiffx is a library of primitives**: new code composes what is
here, and anything genuinely new lands where the next person will find it.

It is one package, `src/spectraldiffx/`. Everything under `src/spectraldiffx/_src/` is private; the public API is
`spectraldiffx.__all__`, re-exported from `src/spectraldiffx/__init__.py` (each
family's `_src/<family>/__init__.py` re-exports its modules first). Three
independent families, each built bottom-up from its grid:

The module map is in [`.claude/rules/code.md`](.claude/rules/code.md).

Inside a family, imports point one way: the grid at the bottom, then
transforms / eigenvalues, then operators, filters and solvers. The families
never import each other. The Fourier solvers module calls its free
functions "Layer 0" and its `eqx.Module` wrappers "Layer 1"; keep that split
when adding a solver.

### Boundaries

- **Upstream: gaussx** (pinned to a release tag in `[tool.uv.sources]` plus
  a `>=` floor in `dependencies`; the package is `gaussx-linalg`, import `gaussx_linalg`). It owns the structured linear algebra:
  the capacitance solver is a `gaussx_linalg.MaskedOperator` over a
  `gaussx_linalg.DiagonalizedOperator` / `circulant_from_symbol`, and the Chebyshev
  Helmholtz solvers diagonalise once with `gaussx_linalg.EigenDecomposition` and
  solve 2-D systems with `gaussx_linalg.kronecker_sum_solve`. Use gaussx's public
  API only; gaussx never imports spectraldiffx.
- **Upstream: functax** (pinned the same way). It owns the function
  approximation under the grids: the Chebyshev nodes
  (`functax.geometry.chebyshev_nodes`) and transforms
  (`functax.transform.ChebyshevTransform1D/2D`), the Clenshaw–Curtis and
  Gauss–Legendre rules (`functax.quad.clenshaw_curtis`, `gauss_legendre`)
  and the associated Legendre functions
  (`functax.basis.polynomial.associated_legendre`). The grid classes,
  differentiation matrices, filters, solvers and the spherical-harmonic
  transform stay here; new nodes, weights or a basis evaluation go to
  functax, which never imports spectraldiffx.
- **Downstream: finitevolX** pins a spectraldiffx release tag and imports
  the elliptic solvers, eigenvalue functions, transforms, `BoundaryCondition`
  and the capacitance solver by name. A rename, a removed name or a changed
  signature breaks it: keep the old name working with a `DeprecationWarning`
  that names the replacement for at least one release, and say in the PR
  that finitevolX must follow. (The solvers module already binds two names
  to one function where both are in use, e.g. `solve_helmholtz_dst1 =
  solve_helmholtz_dst`.)
- **Numerics are JAX.** NumPy runs only at construction time, on concrete
  values (Chebyshev differentiation matrices, capacitance cell
  classification), as do functax's Gauss–Legendre rule and Legendre tables,
  evaluated on the host in float64; the package does not import SciPy,
  which is a test reference (`scipy.fft`, `scipy.special`).
  `import spectraldiffx` loads gaussx and functax, nothing heavier.

## Rules by path

Claude Code loads a rule file when it opens a matching file. With any other agent, read the file before you change anything on its paths.

| Before you change… | Read | It holds |
|---|---|---|
| `src/**`, `scripts/**` | [`.claude/rules/code.md`](.claude/rules/code.md) | Module map, What spectraldiffx is built on, Reuse before you write, The contracts, Python |
| `tests/**` | [`.claude/rules/tests.md`](.claude/rules/tests.md) | What enforces them, Test tiers, Tests that assert on random draws |
| `docs/**`, `README.md`, `mkdocs.yml` | [`.claude/rules/docs.md`](.claude/rules/docs.md) | Documentation |

## Reuse before you write

Before writing a helper, a transform, an eigenvalue formula or a solver,
find out whether it exists:

1. **Search the capability index.**
   [`docs/capabilities.md`](docs/capabilities.md) lists every public
   spectraldiffx name, grouped as the API reference groups it, with a
   one-line summary; then the public API of gaussx. It is generated
   (`uv run poe capabilities`) and checked in the fast tier, so it is current.
2. **Search the private helpers** in the table of `.claude/rules/code.md`: several invariants
   (real input, strict 2/3 mask, resonance check, BC dispatch) live in one
   place each.
3. **If it is missing, add it in the family that owns it**, at the lowest
   layer every caller can reach (a transform in `transforms.py`, an
   eigenvalue formula in `eigenvalues.py`, a per-axis BC in `_BC_DISPATCH`),
   not inline in the one caller you have today; structured linear algebra
   with no spectral content goes to gaussx.
4. **One object, one name.** The deliberate exceptions are the
   backwards-compatible aliases (`solve_helmholtz_dst1` = `solve_helmholtz_dst`,
   `solve_helmholtz_dct2` = `solve_helmholtz_dct`, and their Poisson twins)
   and `CapacitanceSolver`, which gaussx also exports for its generic
   correction (`ALLOWED_SHARED_NAMES` in `scripts/capabilities.py` gives the
   reason).

The table of what to use instead of the usual hand-written code is in [`.claude/rules/code.md`](.claude/rules/code.md), under the same heading.

## Recipes

The step-by-step recipes for the common jobs are the skills in `.claude/skills/<name>/SKILL.md`, plain Markdown that any agent can follow; the read-only reviewers are in `.claude/agents/`.

Downstream users get spectraldiffx's guidance through the Claude Code plugin
in `plugins/spectraldiffx/` (published by `.claude-plugin/marketplace.json`)
and `docs/llms.txt` (served at the site root); see `docs/agents.md`. When the
public API or the headline usage changes, update
`plugins/spectraldiffx/skills/spectral-methods-with-spectraldiffx/` too:
`tests/test_plugin_skill.py` runs its worked example (slow tier) and checks
that every `sdx.X` / `spectraldiffx.X` / `gaussx_linalg.X` it and the plugin
reviewer name still exists.

## Working in the repo

Always run Python tools through `uv run` (never the system Python); `git`,
`ls` and other non-Python commands need no `uv run`.

```bash
uv run poe install              # uv sync --all-groups + pre-commit hooks
uv run poe test                 # the unit tier (-n auto, no coverage)
uv run poe test-docs            # the tests that read a README, a page or a notebook
uv run poe test-extended        # the slow and integration tests (CI runs them after the merge)
uv run poe test-all             # every tier
uv run poe test-cov             # every test with coverage (reports/)
uv run poe lint                 # ruff check .   (entire repo)
uv run poe format-check         # ruff format --check .
uv run poe format               # ruff format . && ruff check --fix .
uv run poe typecheck            # ty check src/spectraldiffx (what CI runs)
uv run poe capabilities         # regenerate docs/capabilities.md
uv run poe docs                 # build the whole site into public/ and check every link
uv run poe docs-check           # validate the sources without the MyST theme
uv run poe docs-serve           # build, then serve public/
```

`uv run poe` lists every task. Run one test from the repo root with
`uv run pytest tests/test_fourier_solvers.py -k dirichlet -v`
(`tests/conftest.py` turns x64 on). Lint and format have no dependency
group of their own: `uv run ruff …` uses the dev extras `uv sync` installs.

### Before every commit

While you work, run the tests of what you changed, once. Before the pull request, run the checks below once, from the repo root, and fix every failure. While you fix one, re-run only what failed; do not repeat a check that passed on the same files. For a bug that is hard to reproduce or a risky change, check as much as you need to.

1. `uv run poe test` and `uv run poe test-docs` (zero failures), plus the slow tests of what you touched.
2. `uv run ruff check .` — the **entire** repo, which includes `tests/` and
   `scripts/`. Never lint a subdirectory.
3. `uv run ruff format --check .`
4. `uv run poe typecheck` (`ty check src/spectraldiffx`, what CI runs).
5. After changing a public API: `uv run poe capabilities`, and the `docs/api`
   entry.
6. After changing docs, docstrings, `docs/myst.yml` or `mkdocs.yml`:
   `uv run poe docs` (what `docs.yml` runs on every PR).
7. After changing a dependency: `uv lock`, and commit `uv.lock`.

If a check cannot run where you are, say which one and leave it to CI.

## How to work

- State your assumptions. If a request has several readings, name them; if something is unclear, stop and ask; say so when a simpler approach exists.
- Do what was asked, with the least code that solves it, in the style of the file you are in. If you notice other work worth doing, list it at the end and leave it alone.
- A bug fix or a feature comes with the test that would have caught it.

## Git, commits and pull requests

- **Never** push to or merge into `main` unless explicitly told to ("push
  to main", "merge to main"). Work on a feature branch and commit locally;
  never run `git push` unless asked. "Merge the branch" means push the
  feature branch, not merge into `main`. Confirm before any action that
  affects a shared branch.
- Commit messages and PR titles follow
  [Conventional Commits](https://www.conventionalcommits.org/) with a
  lowercase subject; CI validates PR titles. Types: `feat`, `fix`, `docs`,
  `style`, `refactor`, `perf`, `test`, `build`, `ci`, `chore`, `revert`.
  Scopes name the area: `fourier`, `transforms`, `solvers`, `capacitance`,
  `operators`, `filters`, `grid`, `chebyshev`, `spherical`, `docs`, `deps`.
  Breaking changes use `!` and a `BREAKING CHANGE:` footer.
- Releases are cut by release-please with plain semver tags (`0.1.1`, no
  `v`); don't bump versions by hand.
- **Never replace or remove an existing PR title or description.** An
  agent asked for a small follow-up tends to write a fresh description
  scoped to its own work and silently discard the rest; read the existing
  description first and only append checklist items or update their status.
- Code review follows [`CODE_REVIEW.md`](CODE_REVIEW.md).
- After you fix a review comment, resolve its thread. Don't resolve threads you didn't address. Where GraphQL is refused (Claude's cloud sessions), use the GitHub tools the session offers for review threads.

## Plans

Plans and scratch design notes go in `.plans/` (gitignored, never
committed); track work in GitHub issues.
