# CLAUDE.md

@AGENTS.md

## Claude Code specifics

- **Run Python through `uv run`**, and run tests from the repo root
  (`tests/conftest.py` turns x64 on). The `poe` tasks run whole tiers; select
  tests with `uv run pytest tests/<file> -k <expr>`.
- **Subagents** (`.claude/agents/`), both read-only, both used by
  `spectraldiffx-review`; run them on any diff that adds code, once, before the pull request:
  - `reuse-reviewer`: does the diff re-implement something in
    `docs/capabilities.md` (spectraldiffx, gaussx) or a shared private
    helper?
  - `spectral-numerics-reviewer`: BC ↔ transform ↔ eigenvalue pairing,
    normalisation, wavenumber scale and axis order, dealiasing, Nyquist,
    null modes and resonance, dtype / complex promotion, traced control
    flow.
- **GitHub.** When the `gh` CLI is unavailable, use the GitHub MCP tools for
  the same operations (PRs, issues, review threads, check runs).
