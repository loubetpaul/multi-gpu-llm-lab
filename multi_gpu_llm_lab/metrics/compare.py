"""Compares the loss curves of runs that should compute the same thing."""

import csv
from collections.abc import Sequence
from pathlib import Path


def read_losses(run_dir: Path) -> list[float]:
    """Return a run's training loss per step, read from its steps.csv."""
    with (run_dir / "steps.csv").open(newline="", encoding="utf-8") as handle:
        return [float(row["loss"]) for row in csv.DictReader(handle)]


def max_loss_gap(reference: Sequence[float], candidate: Sequence[float], steps: int) -> float:
    """Return the largest per-step loss difference over the first `steps` steps."""
    shortest = min(len(reference), len(candidate))
    if shortest < steps:
        raise ValueError(f"a run has only {shortest} steps, the window needs {steps}")

    return max(abs(a - b) for a, b in zip(reference[:steps], candidate[:steps], strict=True))
