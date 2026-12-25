from pathlib import Path

import yaml
from typer.testing import CliRunner

import radoptima
from radoptima.entrypoints.cli import app

CONFIGS = str(Path(__file__).resolve().parents[2] / "configs")
runner = CliRunner()


def test_version():
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert result.output.strip() == radoptima.__version__


def test_config_applies_overrides():
    arguments = ["config", "--config-dir", CONFIGS, "seed=5", "model.dropout=0.3"]
    result = runner.invoke(app, arguments)
    assert result.exit_code == 0, result.output
    config = yaml.safe_load(result.output)
    assert config["seed"] == 5
    assert config["model"]["dropout"] == 0.3
    assert config["dataset"]["name"] == "openkbp"
    assert config["uncertainty"]["method"] == "deterministic"


def test_uncertainty_method_can_be_switched():
    arguments = ["config", "--config-dir", CONFIGS, "uncertainty=mc_dropout"]
    result = runner.invoke(app, arguments)
    assert result.exit_code == 0, result.output
    assert yaml.safe_load(result.output)["uncertainty"]["method"] == "mc_dropout"


def test_unknown_override_fails():
    result = runner.invoke(app, ["config", "--config-dir", CONFIGS, "no_existe=1"])
    assert result.exit_code != 0
