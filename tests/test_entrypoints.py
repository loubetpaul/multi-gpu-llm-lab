from typer.testing import CliRunner

from multi_gpu_llm_lab.entrypoints.app import app

runner = CliRunner()


def test_app_exposes_a_train_command():
    result = runner.invoke(app, ["--help"])

    assert "train" in result.stdout


def test_app_exposes_a_prepare_command():
    result = runner.invoke(app, ["--help"])

    assert "prepare" in result.stdout


def test_prepare_help_documents_the_output_directory_option():
    result = runner.invoke(app, ["prepare", "--help"])

    assert "--out-dir" in result.stdout


def test_train_help_documents_the_config_option():
    result = runner.invoke(app, ["train", "--help"])

    assert "--config" in result.stdout


def test_train_help_lists_the_overridable_config_keys():
    result = runner.invoke(app, ["train", "--help"])

    assert "optim.micro_batch" in result.stdout.replace("\n", "")


def test_train_with_an_unknown_option_exits_with_an_error():
    result = runner.invoke(app, ["train", "--nope", "1"])

    assert result.exit_code != 0


def test_train_with_an_unknown_override_key_exits_with_an_error():
    result = runner.invoke(app, ["train", "--set", "optim.lr=1e-3"])

    assert result.exit_code != 0


def test_compare_prints_the_loss_gap_of_each_candidate_run(tmp_path):
    for name, losses in {"ref": ["11.0", "10.5"], "candidate": ["11.0", "10.25"]}.items():
        (tmp_path / name).mkdir()
        (tmp_path / name / "steps.csv").write_text("step,loss\n" + "".join(f"{i},{v}\n" for i, v in enumerate(losses)))

    result = runner.invoke(app, ["compare", str(tmp_path / "ref"), str(tmp_path / "candidate"), "--steps", "2"])

    assert "0.2500" in result.stdout
