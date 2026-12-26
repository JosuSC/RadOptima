"""T-023: el comando `evaluate`, desde las predicciones guardadas a las tablas y el registro."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hydra import compose, initialize_config_dir
from mlflow.tracking import MlflowClient
from omegaconf import OmegaConf
from typer.testing import CliRunner

from radoptima.contracts import (
    DosePrediction,
    load_prediction,
    load_sample,
    save_prediction,
    save_sample,
)
from radoptima.entrypoints.cli import app
from radoptima.evaluation.accuracy import evaluate_accuracy
from radoptima.evaluation.uncertainty_quality import evaluate_uncertainty

CONFIGS = Path(__file__).resolve().parents[2] / "configs"
SOURCE = "prediccion"
N_PATIENTS = 8


@pytest.fixture
def predicted(tmp_path, make_sample):
    """Guarda una predicción de 8 pacientes como la deja `radoptima predict`, sin usar la red."""

    def build(*overrides, method="mc_dropout", missing_organs=None):
        splits = [f"dataset.splits.validation={N_PATIENTS}", f"uncertainty={method}"]
        with initialize_config_dir(str(CONFIGS), version_base="1.3"):
            config = OmegaConf.to_container(compose("config", overrides=[*splits, *overrides]))
        del config["train"]
        folder = tmp_path / "results" / "predictions" / SOURCE
        for seed in range(N_PATIENTS):
            generator = np.random.default_rng(seed)
            std = generator.uniform(0.5, 3, (16,) * 3)
            dose = 50 + (1 + seed / 4) * std * generator.standard_normal(std.shape)
            missing = (missing_organs or {}).get(seed, ())
            sample = make_sample(seed=seed, split="validation", missing=missing, dose_gy=dose)
            save_sample(sample, tmp_path / "data/processed/validation" / f"pt_{seed}.npz")
            region = sample.possible_dose_mask
            prediction = DosePrediction(
                patient_id=f"pt_{seed}",
                method=method,
                n_samples=1 if method == "deterministic" else 30,
                mean_gy=50.0 * region,
                std_gy=None if method == "deterministic" else std * region,
            )
            save_prediction(prediction, region, folder / f"pt_{seed}.npz")
        (folder / "config.yaml").write_text(OmegaConf.to_yaml(config), encoding="utf-8")
        return folder

    return build


@pytest.fixture
def run(tmp_path, mlruns):
    paths = [f"paths.{name}='{(tmp_path / name).as_posix()}'" for name in ("data", "results")]
    paths += [f"paths.runs='{mlruns.as_posix()}'"]

    def invoke(*arguments, source=SOURCE):
        options = [f"evaluate.run={source}", "evaluate.resamples=50"]
        options += ["evaluate.high_error_fraction=0.5"]
        command = ["evaluate", "--config-dir", str(CONFIGS), *paths, *options, *arguments]
        return CliRunner().invoke(app, command)

    return invoke


@pytest.fixture
def outputs(tmp_path, mlruns):
    """Carpeta de la única evaluación, su tabla por paciente y su registro en MLflow."""

    def read():
        (folder,) = (tmp_path / "results" / "metrics").iterdir()
        client = MlflowClient(f"sqlite:///{(mlruns / 'mlflow.db').as_posix()}")
        table = pd.read_csv(folder / "per_patient.csv", index_col="patient_id")
        return folder, table, client.get_run(folder.name)

    return read


def test_evaluation_leaves_a_table_the_curves_and_a_record(predicted, run, outputs, tmp_path):
    source = predicted()
    result = run()
    assert result.exit_code == 0, result.output
    folder, table, record = outputs()

    assert list(table.index) == [f"pt_{seed}" for seed in range(N_PATIENTS)]
    sample = load_sample(tmp_path / "data/processed/validation/pt_3.npz")
    prediction = load_prediction(source / "pt_3.npz")
    accuracy = evaluate_accuracy(sample, prediction)
    quality = evaluate_uncertainty(sample, prediction, [0.5, 0.8, 0.9, 0.95])
    row = table.loc["pt_3"]
    assert row["method"] == "mc_dropout"
    assert row["dose_score"] == accuracy.dose_score  # el CSV no pierde decimales
    assert row["dvh_score"] == accuracy.dvh_score
    assert row["dvh/PTV70.D95"] == accuracy.dvh_errors["PTV70.D95"]
    assert {name: row[name] for name in quality.metrics} == quality.metrics

    curves = pd.read_csv(folder / "rejection.csv")
    assert list(curves.columns) == ["patient_id", "fraction", "error", "ideal"]
    third = curves[curves["patient_id"] == "pt_3"]
    np.testing.assert_array_equal(third["error"], quality.rejection.error)
    assert len(curves) == N_PATIENTS * len(quality.rejection.fractions)

    assert record.info.status == "FINISHED"
    assert record.data.tags["stage"] == "evaluate"
    assert record.data.tags["parent_runs"] == SOURCE
    assert record.data.params["uncertainty.method"] == "mc_dropout"
    metrics = record.data.metrics
    assert metrics["n_patients"] == N_PATIENTS
    assert metrics["dose_score"] == pytest.approx(table["dose_score"].mean())
    assert metrics["coverage_95"] == pytest.approx(table["coverage_95"].mean())
    assert metrics["coverage_95.low"] <= metrics["coverage_95"] <= metrics["coverage_95.high"]
    assert "auroc_high_error.body.low" in metrics


def test_baseline_only_has_accuracy(predicted, run, outputs):
    predicted(method="deterministic")
    result = run()
    assert result.exit_code == 0, result.output
    folder, table, record = outputs()
    assert table["dose_score"].notna().all()
    assert not [name for name in table if name.startswith(("score", "coverage", "spearman"))]
    assert not (folder / "rejection.csv").exists()
    assert "dvh_score" in record.data.metrics


def test_perturbed_input_only_measures_the_uncertainty(predicted, run, outputs):
    predicted("predict.perturbation=ct_noise", "predict.level=100")
    result = run()
    assert result.exit_code == 0, result.output
    folder, table, record = outputs()
    expected = ["method", "perturbation", "level", "score.body", "score.structures"]
    assert list(table.columns) == expected
    assert set(table["perturbation"]) == {"ct_noise"}
    assert set(table["level"]) == {100}
    assert not (folder / "rejection.csv").exists()
    assert record.data.metrics["score.body"] == pytest.approx(table["score.body"].mean())


def test_incomplete_prediction_is_rejected(predicted, run, tmp_path):
    (predicted() / "pt_5.npz").unlink()
    result = run()
    assert result.exit_code == 1
    assert "pt_5" in result.output
    assert "predict --resume" in result.output
    assert not (tmp_path / "results" / "metrics").exists()


def test_patients_left_out_by_the_perturbation_are_not_missed(predicted, run, outputs):
    perturbation = ["predict.perturbation=drop_oars", "predict.level=1"]
    folder = predicted(
        *perturbation, "perturbation.drop_oars=[1,7]", missing_organs={5: ("Larynx",)}
    )
    (folder / "pt_5.npz").unlink()  # solo tiene 6 órganos: `predict` lo deja fuera
    result = run()
    assert result.exit_code == 0, result.output
    assert "pt_5" not in outputs()[1].index
    (folder / "pt_4.npz").unlink()  # este sí llega al nivel máximo
    result = run()
    assert result.exit_code == 1
    assert "pt_4" in result.output


@pytest.mark.parametrize(
    ("source", "message"),
    [("null", "Falta la predicción"), ("no_existe", "No hay ninguna predicción")],
)
def test_mistakes_are_explained_before_anything_starts(run, tmp_path, source, message):
    result = run(source=source)
    assert result.exit_code == 1
    assert message in result.output
    assert not (tmp_path / "results").exists()
