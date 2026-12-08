"""The `compare` command."""

from pathlib import Path
from typing import Annotated

import typer

from multi_gpu_llm_lab.entrypoints.app import app
from multi_gpu_llm_lab.metrics.compare import max_loss_gap, read_losses

REFERENCE_HELP = "run directory holding the reference steps.csv"
CANDIDATES_HELP = "run directories compared against the reference"
STEPS_HELP = "early steps compared; later on, runs that compute the same thing drift apart chaotically"


@app.command()
def compare(
    reference: Annotated[Path, typer.Argument(help=REFERENCE_HELP)],
    candidates: Annotated[list[Path], typer.Argument(help=CANDIDATES_HELP)],
    steps: Annotated[int, typer.Option(help=STEPS_HELP)] = 50,
) -> None:
    """Print each candidate's largest loss gap to the reference over the first steps."""
    baseline = read_losses(reference)

    for candidate in candidates:
        print(f"{max_loss_gap(baseline, read_losses(candidate), steps):.4f}  {candidate.name}")
