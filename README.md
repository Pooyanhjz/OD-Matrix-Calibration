# od-matrix-calibration

Single-class OD matrix calibration against link counts, with an MSA-based user-equilibrium assignment.

## Setup

Install [uv](https://docs.astral.sh/uv/), then run:

```bash
uv sync
```

## Run

```bash
uv run python scripts/run_single_class_calibration.py --od-file data/od.csv --edges-file data/edges.csv
```

Results are saved in `output/`. To see the options and the expected columns:

```bash
uv run python scripts/run_single_class_calibration.py --help
```

Git ignores `data/`, `output/` and `outputs/`. Never commit real data.

## Development

The calibration method and the original code are my own. The refactoring,
tests and documentation were done with Claude Code, under my direction and
review.
