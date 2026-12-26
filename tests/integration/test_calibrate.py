"""T-024: el comando `calibrate`, y cómo tratan `evaluate` y `predict` lo que deja."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from mlflow.tracking import MlflowClient
from typer.testing import CliRunner

from radoptima.contracts import load_prediction, load_sample
from radoptima.entrypoints import calibration, runs
from radoptima.entrypoints.cli import app
from radoptima.uncertainty import Conformal, SigmaScaling

CONFIGS = Path(__file__).resolve().parents[2] / "configs"
VALIDATION, TEST = "validacion", "prueba"
LEVELS = [0.5, 0.8]  # con 8 pacientes no se puede ajustar el 95 % conformal


@pytest.fixture
def run(tmp_path, mlruns):
    paths = [f"paths.{name}='{(tmp_path / name).as_posix()}'" for name in ("data", "results")]
    paths += [f"paths.runs='{mlruns.as_posix()}'"]

    def invoke(command, *arguments):
        return CliRunner().invoke(app, [command, "--config-dir", str(CONFIGS), *paths, *arguments])

    return invoke


@pytest.fixture
def calibrate(run):
    def invoke(*arguments, fit=VALIDATION, apply=VALIDATION):
        sources = [f"calibrate.fit={fit}", f"calibrate.apply={apply}"]
        return run("calibrate", *sources, f"evaluate.levels={LEVELS}", *arguments)

    return invoke


@pytest.fixture
def both_splits(predicted):
    """La misma red y el mismo método en validación y en test."""
    predicted("predict.runs=[red]", run_id=VALIDATION)
    predicted("predict.runs=[red]", run_id=TEST, split="test", seeds=range(100, 105))


def _recalibrated(tmp_path):
    """La única carpeta de predicciones que no es de las de partida."""
    folders = (tmp_path / "results" / "predictions").iterdir()
    return [folder for folder in folders if folder.name not in (VALIDATION, TEST)]


@pytest.mark.parametrize(
    ("name", "method"),
    [
        ("scaling", SigmaScaling(level=0.95, sigma_offset=0.1)),
        ("conformal", Conformal(levels=LEVELS, sigma_offset=0.1)),
    ],
)
def test_fits_in_validation_and_recalibrates_the_test(
    both_splits, calibrate, run, tmp_path, mlruns, name, method
):
    result = calibrate(f"calibrate.method={name}", apply=TEST)
    assert result.exit_code == 0, result.output
    (folder,) = _recalibrated(tmp_path)
    source, prepared = tmp_path / "results/predictions", tmp_path / "data/processed"

    validation = sorted((source / VALIDATION).glob("*.npz"))
    method = method.fit(
        [load_prediction(path) for path in validation],
        [load_sample(prepared / "validation" / path.name) for path in validation],
    )
    assert sorted(path.stem for path in folder.glob("*.npz")) == [
        f"pt_{n}" for n in range(100, 105)
    ]
    result = load_prediction(folder / "pt_103.npz")
    region = load_sample(prepared / "test/pt_103.npz").possible_dose_mask
    expected = method.transform(load_prediction(source / TEST / "pt_103.npz"), region)
    np.testing.assert_array_equal(result.std_gy, expected.std_gy)
    np.testing.assert_array_equal(result.mean_gy, expected.mean_gy)
    assert result.calibration == method.calibration

    record = MlflowClient(f"sqlite:///{(mlruns / 'mlflow.db').as_posix()}").get_run(folder.name)
    assert record.info.status == "FINISHED"
    assert record.data.tags["stage"] == "calibrate"
    assert record.data.tags["parent_runs"] == f"{VALIDATION},{TEST}"
    assert record.data.params["calibrate.method"] == name
    metrics = record.data.metrics
    assert (metrics["n_fit_patients"], metrics["n_patients"]) == (8, 5)
    assert metrics["zero_std_fraction"] == 0
    assert {key: metrics[key] for key in method.calibration} == method.calibration


def test_evaluate_measures_recalibrated_predictions(both_splits, calibrate, run, tmp_path):
    assert calibrate("calibrate.method=conformal").exit_code == 0
    (folder,) = _recalibrated(tmp_path)
    tables = {}
    for run_id in (VALIDATION, folder.name):
        options = [f"evaluate.levels={LEVELS}", "evaluate.resamples=50"]
        options += ["evaluate.high_error_fraction=0.5"]
        result = run("evaluate", f"evaluate.run={run_id}", *options)
        assert result.exit_code == 0, result.output
        metrics = Path(result.output.split("Métricas: ")[-1].strip())
        tables[run_id] = pd.read_csv(metrics / "per_patient.csv", index_col="patient_id")
    before, after = tables.values()
    assert before["calibration"].isna().all()
    assert set(after["calibration"]) == {"conformal"}
    assert set(after["method"]) == {"mc_dropout"}
    pd.testing.assert_series_equal(after["dose_score"], before["dose_score"])
    np.testing.assert_allclose(after["spearman_voxel"], before["spearman_voxel"], atol=1e-6)
    assert before["coverage_80"].mean() < 0.7  # la σ del ejemplo se queda corta
    assert after["coverage_80"].mean() >= 0.8


def test_an_interrupted_recalibration_cannot_be_mixed(
    both_splits, calibrate, run, tmp_path, monkeypatch
):
    save = calibration.save_prediction

    def interrupted(prediction, mask, path):
        if path.name == "pt_3.npz":
            raise KeyboardInterrupt
        save(prediction, mask, path)

    monkeypatch.setattr(calibration, "save_prediction", interrupted)
    assert calibrate("calibrate.method=scaling").exit_code == 130
    (folder,) = _recalibrated(tmp_path)

    result = run("evaluate", f"evaluate.run={folder.name}")
    assert result.exit_code == 1
    assert "radoptima calibrate" in result.output
    assert "--resume" not in result.output
    result = run("predict", "--resume", folder.name)
    assert result.exit_code == 1
    assert "radoptima calibrate" in result.output
    assert not (folder / "pt_3.npz").exists()


@pytest.mark.parametrize(
    ("sources", "options", "message"),
    [
        ({"fit": "null"}, [], "calibrate.fit"),
        ({"apply": "null"}, [], "calibrate.apply"),
        ({"fit": "no_existe"}, [], "No hay ninguna predicción"),
        ({"fit": TEST, "apply": TEST}, [], "solo se ajusta con validación"),
        ({}, ["calibrate.method=otro"], "no está programado"),
        ({}, ["evaluate.levels=[0.95]", "calibrate.method=conformal"], "al menos 19 pacientes"),
    ],
)
def test_mistakes_are_explained_before_anything_starts(
    both_splits, calibrate, tmp_path, sources, options, message
):
    result = calibrate(*options, **sources)
    assert result.exit_code == 1
    assert message in result.output
    assert not _recalibrated(tmp_path)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"overrides": ["predict.runs=[otra]"]}, "predict.runs"),
        ({"overrides": ["predict.runs=[red]", "uncertainty.samples=10"]}, "uncertainty"),
        ({"overrides": ["predict.runs=[red]"], "method": "tta"}, "uncertainty"),
        (
            {
                "overrides": [
                    "predict.runs=[red]",
                    "predict.perturbation=ct_noise",
                    "predict.level=100",
                ]
            },
            "perturbada",
        ),
    ],
)
def test_only_the_same_method_can_be_recalibrated(
    both_splits, predicted, calibrate, tmp_path, changes, message
):
    overrides = changes.pop("overrides")
    predicted(*overrides, run_id=TEST, split="test", seeds=range(100, 105), **changes)
    result = calibrate(apply=TEST)
    assert result.exit_code == 1
    assert message in result.output
    assert not _recalibrated(tmp_path)


def test_baseline_and_incomplete_predictions_are_rejected(predicted, calibrate, tmp_path):
    folder = predicted(run_id=VALIDATION)
    (folder / "pt_5.npz").unlink()
    result = calibrate()
    assert result.exit_code == 1
    assert "pt_5" in result.output
    predicted(run_id=VALIDATION, method="deterministic")
    result = calibrate()
    assert result.exit_code == 1
    assert "no tiene incertidumbre" in result.output
    assert not _recalibrated(tmp_path)


def test_recalibrating_twice_is_rejected(both_splits, calibrate, tmp_path):
    assert calibrate("calibrate.method=scaling").exit_code == 0
    (folder,) = _recalibrated(tmp_path)
    assert runs.read_yaml(folder / runs.CONFIG)["calibrate"]["method"] == "scaling"
    result = calibrate(apply=folder.name)
    assert result.exit_code == 1
    assert "ya está recalibrada" in result.output
    assert _recalibrated(tmp_path) == [folder]
