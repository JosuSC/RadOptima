"""T-015: el comando `train` completo, del paciente preparado al registro en MLflow."""

from pathlib import Path

import pytest
import yaml
from mlflow.tracking import MlflowClient
from typer.testing import CliRunner

from radoptima.contracts import save_sample
from radoptima.entrypoints import training
from radoptima.entrypoints.cli import app
from radoptima.models import load_checkpoint

CONFIGS = str(Path(__file__).resolve().parents[2] / "configs")


@pytest.fixture
def run(tmp_path, make_sample):
    """Lanza `radoptima train` con una red diminuta y tres pacientes preparados."""
    for seed, split in enumerate(["train", "train", "validation"]):
        path = tmp_path / "data" / "processed" / split / f"pt_{seed}.npz"
        save_sample(make_sample(seed=seed, split=split), path)
    folders = {"data": "data", "checkpoints": "checkpoints", "runs": "mlruns"}
    paths = [f"paths.{key}='{(tmp_path / name).as_posix()}'" for key, name in folders.items()]
    tiny = ["model.levels=2", "model.base_channels=2", "train.workers=0", "train.device=cpu"]
    tiny += ["dataset.splits.train=2", "dataset.splits.validation=1", "train.epochs=2"]

    def invoke(*arguments, resume=None):
        extra = ["--resume", resume] if resume else tiny
        command = ["train", "--config-dir", CONFIGS, *extra, *paths, *arguments]
        return CliRunner().invoke(app, command)

    return invoke


@pytest.fixture
def stored(tmp_path):
    """La única ejecución registrada en MLflow."""

    def read():
        client = MlflowClient(f"sqlite:///{(tmp_path / 'mlruns' / 'mlflow.db').as_posix()}")
        (experiment,) = [e for e in client.search_experiments() if e.name == "desarrollo"]
        (found,) = client.search_runs([experiment.experiment_id])
        epochs = [m.step for m in client.get_metric_history(found.info.run_id, "train_loss")]
        return found, epochs

    return read


def test_training_leaves_a_complete_record(run, stored, tmp_path):
    result = run("seed=4")
    assert result.exit_code == 0, result.output
    record, epochs = stored()
    folder = tmp_path / "checkpoints" / record.info.run_id
    assert record.info.status == "FINISHED"
    assert epochs == [1, 2]
    assert record.data.tags["stage"] == "train"
    assert len(record.data.tags["git_commit"]) == 40
    assert record.data.params["seed"] == "4"
    assert {"validation_dose_score", "validation_dvh_score", "epoch_seconds"} <= set(
        record.data.metrics
    )
    names = {"best.pt", "last.pt", "config.yaml", "environment.txt"}
    assert {file.name for file in folder.iterdir()} == names
    config = yaml.safe_load((folder / "config.yaml").read_text(encoding="utf-8"))
    assert config["train"]["epochs"] == 2
    assert "torch: " in (folder / "environment.txt").read_text(encoding="utf-8")


def test_interrupted_training_continues_in_the_same_run(run, stored, tmp_path, monkeypatch):
    fit = training.fit

    def interrupted(*arguments):
        yield next(fit(*arguments))
        raise KeyboardInterrupt

    monkeypatch.setattr(training, "fit", interrupted)
    assert run().exit_code == 130
    record, epochs = stored()
    assert record.info.status == "KILLED"
    assert epochs == [1]

    monkeypatch.setattr(training, "fit", fit)
    result = run(resume=record.info.run_id)
    assert result.exit_code == 0, result.output
    record, epochs = stored()
    assert record.info.status == "FINISHED"
    assert epochs == [1, 2]
    assert "git_commit_resumed" in record.data.tags
    assert load_checkpoint(tmp_path / "checkpoints" / record.info.run_id / "last.pt").epoch == 2


def test_failed_training_is_recorded_as_failed(run, stored, monkeypatch):
    def broken(*arguments):
        raise RuntimeError("se acabó la memoria")
        yield

    monkeypatch.setattr(training, "fit", broken)
    assert isinstance(run().exception, RuntimeError)
    assert stored()[0].info.status == "FAILED"


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["train.epochs=null"], "train.epochs=100"),
        (["train.loss=l2"], "train.loss: «l2» no está programado"),
        (["model.in_channels=8"], "model.in_channels es 8 y el tensor tiene 9"),
        (["dataset.splits.train=200"], "hay 2 pacientes y deberían ser 200"),
    ],
)
def test_mistakes_are_explained_before_anything_starts(run, tmp_path, arguments, message):
    result = run(*arguments)
    assert result.exit_code == 1
    assert message in result.output
    assert not (tmp_path / "checkpoints").exists()
    assert not (tmp_path / "mlruns").exists()


def test_resume_needs_a_checkpoint_and_keeps_its_configuration(run):
    missing = run(resume="no_existe")
    assert missing.exit_code == 1
    assert "No hay nada que continuar" in missing.output
    changed = run("train.lr=0.5", resume="no_existe")
    assert changed.exit_code == 1
    assert "quita los cambios" in changed.output
