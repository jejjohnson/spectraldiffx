---
paths:
  - "tests/**"
---

# Tests

## What enforces them

Most rules here are tests in the fast tier, so CI tells you when one breaks.
Read the test's docstring before changing what it checks.

| Test | Enforces |
|---|---|
| `tests/test_api_docs.py` | Every name in `__all__` has a `::: spectraldiffx.<name>` entry under `docs/api/`, and every entry is a public name |
| `tests/test_capabilities.py` | `docs/capabilities.md` is current; no spectraldiffx name shadows a gaussx one (except `ALLOWED_SHARED_NAMES`) |
| `tests/test_docs.py` | Every `python` fence in `README.md`, `docs/*.md` and `docs/theory/*.md` runs (mktestdocs, one namespace per page; `docs/theory/elliptic_solvers.md` is excluded as signature sketches) |
| `tests/test_tracing.py` | `jit`, `vmap` and `grad` across `CASES`, a representative set of the public transforms, operators, filters and solvers |
| `tests/test_float32.py` | float32 stays float32 with x64 off and matches the float64 result |
| `tests/test_transforms_scipy.py` | DCT / DST I–IV and inverses agree with `scipy.fft` (odd and prime N, both norms, n-D, negative axes, dtypes) |
| `tests/test_solvers_dense.py` | Every `_BC_DISPATCH` entry: the transform basis diagonalises the dense FD2 matrix with the package's eigenvalues; 2-D / 3-D solves match a dense Kronecker-sum solve |
| `tests/test_null_mode.py` | The null-mode / `zero_mean` policy of the Fourier and spherical solvers |
| `tests/test_guards.py`, `tests/test_edge_cases.py` | Input guards (DCT-I length, transform type, `dealias`, `L = N·dx`, resonant `λ`, negative `alpha`) and input corners (N = 1, complex input, `spectral=True`) |
| `tests/test_anisotropic.py` | Non-square grids with a different length per axis: no swapped axes |
| `tests/test_correctness.py` | Parseval, spectral convergence, dealiasing of products, conservation in model dynamics |
| `tests/test_plugin_skill.py` | The downstream plugin's named API exists; its worked example runs and its claims hold (slow) |
| `tests/test_release_please_config.py` | Release tags are plain semver (`0.1.1`, no component, no `v`) |
| ruff (`uv run poe lint`), ty (`uv run poe typecheck`) | Lint (including the numpydoc section format and sorted `__all__`) and types on `src/spectraldiffx/` |

### Test tiers

The tiers, their names and the workflows are the same in every repository of the stack; the rules are in geostack's [testing strategy](https://github.com/jejjohnson/geostack/blob/main/docs/design/testing_strategy.md).

- **Unmarked (unit):** offline, deterministic, at most 5 s. The job summary lists every test over that, and CI fails one that takes over 10 s in a file the pull request changes. The margin is for slow runners and for compilation, which the first test to need a function pays for.
- **`@pytest.mark.docs`:** reads a README, a docs page, a notebook or a skill card. A docs-only pull request runs only these, so CI fails an unmarked test that opens such a file.
- **`@pytest.mark.slow`:** correct but over 5 s. Make it smaller first; for a parametrised sweep, mark only the expensive cases (`pytest.param(..., marks=pytest.mark.slow)`, as `test_solvers_dense.py` does).
- **`@pytest.mark.integration`:** an end-to-end workflow, or several stack libraries together (registered; no test uses it yet).
- **`@pytest.mark.validation`:** compares with a reference outside the repository: published numbers, data, another implementation (registered; no test uses it yet).

| Event | Tiers |
|---|---|
| Pull request | unit and docs, by what changed |
| Pull request with the `ci:full` label | slow and integration too |
| Push to main, or `gh workflow run ci.yml --ref <branch>` | unit, docs, slow, integration |
| Weekly (`full-tests.yml`) | all, on the lowest and the newest Python |

Coverage of the unit tier is gated by `fail_under` in `pyproject.toml`. A failure on main files an issue labelled `ci-failure`, and the next run that passes the same tests closes it. `uv run --script .github/scripts/ci.py plan origin/main` shows what a branch would run. What differs from other repositories goes in `[tool.geostack.ci]` in `pyproject.toml`; `ci.yml` and the `ci*.py` scripts are synced from pypackage_template and are never edited here. Run the slow tests of what you touched locally (`uv run pytest -m slow tests/<file>`). `filterwarnings = error` turns any warning into a failure (JAX deprecation notices stay visible); `xfail_strict = true`.

### Tests that assert on random draws

The library draws no random numbers; tests use random *fields* as inputs.

- Draw them from a seeded `np.random.default_rng(seed)` (or a fixed key),
  so a failure reproduces.
- Compare against a closed form, `scipy.fft`, a dense matrix or a float64
  reference, and say in a comment where the tolerance comes from (as
  `test_float32.py` and `test_tracing.py` do: the measured error and the
  margin above it).
- One behaviour per test; use fixtures for different equations and grids.
