"""T-018 a T-020: el comando `predict`, desde los modelos entrenados a las predicciones."""

import shutil
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from hydra import compose, initialize_config_dir
from mlflow.tracking import MlflowClient
from omegaconf import OmegaConf
from typer.testing import CliRunner

from radoptima.contracts import load_prediction, save_sample
from radoptima.entrypoints import prediction
from radoptima.entrypoints.cli import app
from radoptima.models import UNet3D, save_checkpoint
from radoptima.uncertainty import MCDropout

CONFIGS = Path(__file__).resolve().parents[2] / "configs"
TINY = ["model.levels=2", "model.base_channels=2", "train.epochs=1", "train.device=cpu"]
TINY += ["dataset.splits.train=0", "dataset.splits.validation=2", "dataset.splits.test=1"]


@pytest.fixture
def trained(tmp_path, make_sample):
    """Tres modelos sin entrenar, guardados como los deja `radoptima train`, y tres pacientes."""
    patients = [("validation", 0, ()), ("validation", 1, ("Larynx",)), ("test", 2, ())]
    for split, seed, missing in patients:
        path = tmp_path / "data" / "processed" / split / f"pt_{seed}.npz"
        save_sample(make_sample(seed=seed, split=split, missing=missing), path)
    for seed, name in enumerate(["a", "b", "c"]):
        with initialize_config_dir(str(CONFIGS), version_base="1.3"):
            config = compose("config", overrides=[*TINY, f"seed={seed}"])
        folder = tmp_path / "checkpoints" / name
        torch.manual_seed(seed)
        model = UNet3D(**{key: value for key, value in config.model.items() if key != "name"})
        torch.nn.init.constant_(model.head.bias, 0.5)  # dosis positivas: que no las recorte el 0
        save_checkpoint(folder / "best.pt", model, epoch=1)
        (folder / "config.yaml").write_text(OmegaConf.to_yaml(config), encoding="utf-8")
        (folder / "environment.txt").write_text("commit: abc\n", encoding="utf-8")
    return tmp_path / "checkpoints"


@pytest.fixture
def run(tmp_path, trained, mlruns):
    names = {"data": "data", "checkpoints": "checkpoints", "runs": "mlruns", "results": "results"}
    paths = [f"paths.{key}='{(tmp_path / name).as_posix()}'" for key, name in names.items()]

    def invoke(*arguments, resume=None):
        extra = ["--resume", resume] if resume else ["predict.device=cpu"]
        command = ["predict", "--config-dir", str(CONFIGS), *extra, *paths, *arguments]
        return CliRunner().invoke(app, command)

    return invoke


@pytest.fixture
def outputs(tmp_path):
    """Predicciones guardadas de la única ejecución, por paciente."""

    def read():
        (folder,) = (tmp_path / "results" / "predictions").iterdir()
        return folder, {path.stem: load_prediction(path) for path in folder.glob("*.npz")}

    return read


@pytest.mark.parametrize(
    ("arguments", "method", "n_samples"),
    [
        (["predict.runs=[a]"], "deterministic", 1),
        (["predict.runs=[a]", "uncertainty=mc_dropout", "uncertainty.samples=3"], "mc_dropout", 3),
        (["predict.runs=[a]", "uncertainty=tta"], "tta", 18),
        (["predict.runs=[a,b,c]", "uncertainty=ensemble", "uncertainty.members=3"], "ensemble", 3),
    ],
)
def test_every_method_predicts_the_validation_patients(
    run, outputs, tmp_path, arguments, method, n_samples
):
    result = run(*arguments)
    assert result.exit_code == 0, result.output
    folder, predictions = outputs()
    assert set(predictions) == {"pt_0", "pt_1"}
    for patient, predicted in predictions.items():
        assert (predicted.patient_id, predicted.method) == (patient, method)
        assert predicted.n_samples == n_samples
        # Si se cargara dos veces la misma red, el ensemble no tendría incertidumbre
        assert n_samples == 1 or predicted.std_gy.max() > 0
    client = MlflowClient(f"sqlite:///{(tmp_path / 'mlruns' / 'mlflow.db').as_posix()}")
    record = client.get_run(folder.name)
    assert record.info.status == "FINISHED"
    assert record.data.tags["stage"] == "predict"
    assert record.data.tags["parent_runs"] == ",".join(yaml.safe_load(arguments[0].split("=")[1]))
    assert record.data.metrics["n_patients"] == 2
    assert record.data.metrics["seconds_per_patient"] > 0


def test_interrupted_prediction_continues_where_it_was(run, outputs, monkeypatch):
    arguments = ["predict.runs=[a]", "uncertainty=mc_dropout", "uncertainty.samples=2"]
    predict, calls = MCDropout.predict, []

    def interrupted(self, sample):
        calls.append(sample.patient_id)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return predict(self, sample)

    monkeypatch.setattr(MCDropout, "predict", interrupted)
    assert run(*arguments).exit_code == 130
    folder, predictions = outputs()
    assert set(predictions) == {"pt_0"}

    result = run(resume=folder.name)
    assert result.exit_code == 0, result.output
    assert calls == ["pt_0", "pt_1", "pt_1"]
    assert set(outputs()[1]) == {"pt_0", "pt_1"}


def test_perturbed_input_changes_the_prediction(run, outputs, tmp_path):
    assert run("predict.runs=[a]").exit_code == 0
    folder, clean = outputs()
    shutil.rmtree(folder)
    result = run("predict.runs=[a]", "predict.perturbation=ct_noise", "predict.level=400")
    assert result.exit_code == 0, result.output
    noisy = outputs()[1]
    assert not np.array_equal(noisy["pt_0"].mean_gy, clean["pt_0"].mean_gy)


def test_patients_with_too_few_organs_leave_the_whole_curve(run, outputs):
    arguments = ["predict.perturbation=drop_oars", "predict.level=1", "predict.runs=[a]"]
    result = run(*arguments, "perturbation.drop_oars=[1,7]")
    assert result.exit_code == 0, result.output
    assert set(outputs()[1]) == {"pt_0"}  # pt_1 solo tiene 6 órganos


def test_test_patients_need_an_explicit_confirmation(run, outputs, tmp_path):
    refused = run("predict.runs=[a]", "predict.split=test")
    assert refused.exit_code == 1
    assert "ejecución final" in refused.output
    assert not (tmp_path / "results").exists()
    assert run("predict.runs=[a]", "predict.split=test", "predict.final_test=true").exit_code == 0
    assert set(outputs()[1]) == {"pt_2"}


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ([], "Falta el modelo"),
        (["predict.runs=[no_existe]"], "No hay ningún modelo"),
        (["predict.runs=[a,b]"], "deterministic necesita 1 modelos y predict.runs tiene 2"),
        (["predict.runs=[a,b]", "uncertainty=ensemble"], "ensemble necesita 5 modelos"),
        (["predict.runs=[a]", "predict.split=otra"], "no es una partición"),
        (["predict.runs=[a]", "predict.perturbation=ct_noise"], "van juntos"),
        (
            ["predict.runs=[a]", "predict.perturbation=ct_noise", "predict.level=7"],
            "ct_noise=7 no está en",
        ),
    ],
)
def test_mistakes_are_explained_before_anything_starts(run, tmp_path, arguments, message):
    result = run(*arguments)
    assert result.exit_code == 1
    assert message in result.output
    assert not (tmp_path / "results").exists()


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"train": {"lr": 0.5}}, "b no se entrenó con la misma configuración que a"),
        ({"model": {"dropout": 0.1}}, "b no se entrenó con la misma configuración que a"),
        ({"seed": 0}, "misma semilla"),
        ({"train": {"workers": 7}}, None),
    ],
)
def test_ensemble_members_may_only_differ_in_the_seed(run, trained, change, message):
    path = trained / "b" / "config.yaml"
    config = OmegaConf.merge(OmegaConf.load(path), change)
    path.write_text(OmegaConf.to_yaml(config), encoding="utf-8")
    result = run("predict.runs=[a,b]", "uncertainty=ensemble", "uncertainty.members=2")
    assert result.exit_code == (0 if message is None else 1), result.output
    assert message is None or message in result.output


def test_bagging_needs_networks_trained_with_bootstrap(run):
    result = run("predict.runs=[a,b]", "uncertainty=bagging", "uncertainty.members=2")
    assert result.exit_code == 1
    assert "entrenadas con train.bootstrap" in result.output


def test_different_commits_are_reported(run, trained, caplog):
    (trained / "b" / "environment.txt").write_text("commit: otro\n", encoding="utf-8")
    arguments = ["predict.runs=[a,b]", "uncertainty=ensemble", "uncertainty.members=2"]
    with caplog.at_level("WARNING", logger=prediction.__name__):
        assert run(*arguments).exit_code == 0
    assert "commits distintos" in caplog.text
