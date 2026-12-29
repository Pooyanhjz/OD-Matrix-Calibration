# CLAUDE.md

Single-class OD matrix calibration with MSA-based user-equilibrium assignment (BPR costs) and projected gradient
steps. The owner is a transport engineer learning software engineering, with little time.

The default branch is `master`, not `main`.

## Commands

```bash
uv sync                      # set up
uv run pytest                # tests
uv run ruff check            # lint
uv run ruff format --check   # formatting
uv run python scripts/run_single_class_calibration.py --help
```

## Rules

1. Preserve the calibration method and existing functionality. No rewrites for style. Prefer the smallest change
   that solves the problem.
2. Never mix refactoring with a change in numerical results. If a bug fix changes results, stop, show before/after
   numbers on a small example, and wait for the owner's decision. It gets its own issue and PR.
3. Before refactoring, add characterization tests that lock in current outputs on a small invented network. Mark
   known bugs clearly in those tests.
4. The owner does ALL Git and GitHub operations. Never stage, commit, push, switch branches or use `gh`. Give the
   exact commands instead. Read-only Git (`status`, `log`, `diff`) is fine.
5. Use only small invented data. If you see client data, company names or secrets, stop and say so.
6. Separate CONFIRMED (reproduced by running code) from SUSPECTED. Do not claim tests pass without running them.
7. Keep messages short and in plain language: what, why, what comes next. One step at a time. Say so if you disagree.

## Workflow

Planning files are in `.planning/` (local, not in Git): `review.md` with findings and decisions, `roadmap.md`, and
`issues/`. Work on one issue at a time, only when the owner says "start #N":

1. Give the commands to update `master` and create the branch. Wait, then check with `git status`.
2. Give a plan of at most 5 lines. Wait for approval.
3. Implement only that issue, with tests. Run ruff and pytest.
4. Summarise the changes, name 1-3 places to read, and ask one question to check understanding.
5. Give small commits (files and message), the push command, and a PR title and description with "Closes #N".
6. Stop until the owner says it is merged. Then update `.planning/roadmap.md`.

## Conventions

- **Layout:** `src/odcalib/` with small modules, one responsibility each; `tests/` with one test file per module;
  `scripts/` for runnable scripts; `docs/` for the method specification and data dictionary.
- **Packaging:** uv, `pyproject.toml`, committed `uv.lock`, `uv_build`, Python >=3.12, `.python-version`. pytest and
  ruff in the dev group. Bounded versions for key dependencies. Run everything through `uv run`.
- **Code:** small functions, clear docstrings, inputs validated early with helpful ValueError/TypeError messages,
  inputs never mutated.
- **Tests:** pytest, written before the implementation where practical. Small invented data only, expected values
  worked out by hand, `pytest.approx` for floats, `parametrize` for invalid inputs, tests for "does not change input".
- **Quality:** `ruff check` and `ruff format` clean before every PR.
- **CI:** one GitHub Actions workflow on pull requests and pushes to `master`: `uv sync --locked`, `ruff check`,
  `ruff format --check`, `pytest`. Read-only permissions. Pin actions to a commit SHA; look it up, never invent it.
- **Data:** never commit real data. `data/`, `output/` and `outputs/` are git-ignored. `DATA.md` documents the source
  and expected columns.
- **README:** problem, setup, how to run, data, results, limitations.
- **Git:** branches named `feat/`, `fix/`, `chore/` or `docs/`. Small commits with short imperative messages
  ("Add input validation to compute_metrics"). One topic per PR. Do not add a Co-Authored-By line to commit messages,
  or a "Generated with Claude Code" line to PR descriptions.
