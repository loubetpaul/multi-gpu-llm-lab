import csv

import pytest

from multi_gpu_llm_lab.metrics.compare import max_loss_gap, read_losses


def write_steps(path, losses):
    path.mkdir(parents=True, exist_ok=True)
    with (path / "steps.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["step", "loss"])
        writer.writerows(enumerate(losses))

    return path


def test_read_losses_returns_the_loss_column_in_step_order(tmp_path):
    run = write_steps(tmp_path / "run", [11.0, 10.5, 9.75])

    losses = read_losses(run)

    assert losses == [11.0, 10.5, 9.75]


def test_max_loss_gap_of_identical_curves_is_zero():
    gap = max_loss_gap([11.0, 10.5, 9.75], [11.0, 10.5, 9.75], steps=3)

    assert gap == 0.0


def test_max_loss_gap_returns_the_largest_per_step_difference():
    gap = max_loss_gap([11.0, 10.5, 9.75], [11.0, 10.25, 9.5], steps=3)

    assert gap == 0.25


def test_max_loss_gap_ignores_the_steps_after_the_window():
    gap = max_loss_gap([11.0, 10.5, 6.0], [11.0, 10.5, 6.5], steps=2)

    assert gap == 0.0


def test_max_loss_gap_with_a_run_shorter_than_the_window_raises():
    with pytest.raises(ValueError, match="2 steps"):
        max_loss_gap([11.0, 10.5, 9.75], [11.0, 10.5], steps=3)
