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
    arguments = ["config", "--config-dir", CONFIGS, "seed=5", "solver.name=SCS"]
    result = runner.invoke(app, arguments)
    assert result.exit_code == 0, result.output
    config = yaml.safe_load(result.output)
    assert config["seed"] == 5
    assert config["solver"] == {"kind": "cvxpy_reference", "name": "SCS"}
    assert config["dataset"]["name"] == "portpy"


def test_unknown_override_fails():
    result = runner.invoke(app, ["config", "--config-dir", CONFIGS, "no_existe=1"])
    assert result.exit_code != 0
