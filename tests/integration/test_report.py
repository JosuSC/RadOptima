"""T-028: el comando `report`, desde las predicciones guardadas hasta el informe."""

import shutil
from pathlib import Path

import pandas as pd
import pytest
from mlflow.tracking import MlflowClient
from typer.testing import CliRunner

from radoptima.entrypoints.cli import app
from radoptima.tracking.mlflow_tracker import MlflowRunTracker

CONFIGS = Path(__file__).resolve().parents[2] / "configs"
OPTIONS = ["evaluate.resamples=50", "evaluate.high_error_fraction=0.5"]


@pytest.fixture
def run(tmp_path, mlruns):
    folders = ("data", "results", "checkpoints")
    paths = [f"paths.{name}='{(tmp_path / name).as_posix()}'" for name in folders]
    paths += [f"paths.runs='{mlruns.as_posix()}'"]

    def invoke(command, *arguments):
        return CliRunner().invoke(
            app, [command, "--config-dir", str(CONFIGS), *paths, *OPTIONS, *arguments]
        )

    return invoke


@pytest.fixture
def evaluate(run):
    """Evalúa una predicción y devuelve el `run_id` de la evaluación."""

    def invoke(folder, *arguments):
        result = run("evaluate", f"evaluate.run={folder.name}", *arguments)
        assert result.exit_code == 0, result.output
        return result.output.strip().rsplit("\n", 1)[-1].replace("\\", "/").rsplit("/", 1)[-1]

    return invoke


@pytest.fixture
def other_mlruns(tmp_path, mlruns):
    """El registro de otro ordenador."""
    folder = tmp_path / "kaggle"
    shutil.copytree(mlruns, folder)
    return folder


def record(mlruns, **metrics):
    """Registra una ejecución con los valores de cada métrica en cada paso."""
    tracker = MlflowRunTracker(mlruns, "desarrollo")
    tracker.start_run({}, {})
    run_id = tracker.run_id
    for name, values in metrics.items():
        for step, value in enumerate(values, start=1):
            tracker.log_metrics({name: value}, step=step)
    tracker.end_run("FINISHED")
    return run_id


def only_report(tmp_path):
    (folder,) = (tmp_path / "results" / "report").iterdir()
    return folder


def test_report_goes_from_the_predictions_to_the_document(
    predicted, run, evaluate, tmp_path, mlruns, other_mlruns
):
    # Tres redes: dos de este ordenador, una de ellas en dos sesiones, y otra de Kaggle
    networks = [
        record(mlruns, epoch_seconds=[1800, 1800], gpu_memory_gb=[5, 6]),
        record(mlruns, epoch_seconds=[3600, 1800, 1800], gpu_memory_gb=[5, 5, 5]),
        record(other_mlruns, epoch_seconds=[7200], gpu_memory_gb=[9]),
    ]
    for network, gpu in zip(networks, ("RTX 4060", "RTX 4060", "Tesla T4"), strict=True):
        folder = tmp_path / "checkpoints" / network
        folder.mkdir(parents=True)
        (folder / "environment.txt").write_text(f"gpu: {gpu}\n", encoding="utf-8")
    source = record(mlruns, seconds_per_patient=[4.0, 0.25], gpu_memory_gb=[2.0])
    single, every = f"predict.runs=[{networks[0]}]", f"predict.runs=[{','.join(networks)}]"

    evaluate(predicted(single, method="deterministic", run_id="base"))
    ensemble = evaluate(predicted(every, method="ensemble", run_id=source))
    for level in (50, 100):
        noisy = [every, "predict.perturbation=ct_noise", f"predict.level={level}"]
        evaluate(predicted(*noisy, method="ensemble", run_id=f"ruido_{level}"))
    sources = [f"calibrate.fit={source}", f"calibrate.apply={source}"]
    result = run("calibrate", "calibrate.method=scaling", *sources)
    assert result.exit_code == 0, result.output
    calibrated = result.output.strip().rsplit("\n", 1)[-1].replace("\\", "/").rsplit("/", 1)[-1]
    evaluate(tmp_path / "results" / "predictions" / calibrated)

    trackers = f"report.trackers=['{mlruns.as_posix()}','{other_mlruns.as_posix()}']"
    result = run("report", trackers)
    assert result.exit_code == 0, result.output
    folder = only_report(tmp_path)
    assert folder.name.startswith("validation_")
    assert folder.name in result.output

    drawn = {path.stem for path in (folder / "figures").iterdir()}
    assert drawn == {
        "01_patients_deterministic",
        "01_patients_ensemble_30",
        "01_patients_ensemble_30_scaling",
        "02_error_vs_uncertainty",
        "03_calibration",
        "04_rejection",
        "05_dvh_deterministic",
        "05_dvh_ensemble_30",
        "06_perturbations",
    }
    text = (folder / "report.md").read_text(encoding="utf-8")
    assert all(f"figures/{name}.png" in text for name in drawn)
    assert "Se entrenó en GPU distintas (RTX 4060, Tesla T4)" in text
    assert "su cobertura es optimista" in text

    # Los mismos números que `evaluate` dejó en MLflow
    summary = pd.read_csv(folder / "tables/summary.csv").set_index("run_id")
    client = MlflowClient(f"sqlite:///{(mlruns / 'mlflow.db').as_posix()}")
    logged = client.get_run(ensemble).data.metrics
    names = {"dose_score": "dose_score", "dvh_score": "dvh_score", "ause": "ause"}
    names |= {"spearman_voxel": "spearman_voxel", "coverage_95.low": "coverage_95.low"}
    names |= {"spearman_patient": "spearman_patient.body"}
    names |= {f"auroc_high_error{k}": f"auroc_high_error.body{k}" for k in ("", ".low", ".high")}
    for ours, theirs in names.items():
        assert summary.loc[ensemble, ours] == pytest.approx(logged[theirs], abs=1e-12), ours

    cost = pd.read_csv(folder / "tables/cost.csv").set_index("model").loc["Ensemble (M=30)"]
    assert cost["n_networks"] == 3
    assert cost["training_hours"] == pytest.approx(1 + 2 + 2)
    assert (cost["training_memory_gb"], cost["training_gpu"]) == (9, "RTX 4060 + Tesla T4")
    assert (cost["seconds_per_patient"], cost["inference_memory_gb"]) == (0.25, 2)  # la última
    assert summary["seconds_per_patient"].dropna().tolist() == [0.25, 0.25]  # y la recalibrada


def test_the_volumes_are_of_the_prediction_of_each_method(
    predicted, run, evaluate, tmp_path, monkeypatch
):
    evaluate(predicted(method="deterministic", run_id="base"))
    dropout = predicted()
    evaluate(dropout)
    loads = {}

    def spy(results, load_cases, *_):
        patients = list(results.baseline.patients.index[[3, 0]])
        for evaluation in results.clean:
            loads[evaluation.method] = patients, load_cases(evaluation, patients)
        (dropout / f"{patients[0]}.npz").unlink()
        assert load_cases(results.methods[0], patients) is None  # falta un volumen

    monkeypatch.setattr("radoptima.entrypoints.report.write_report", spy)
    result = run("report")
    assert result.exit_code == 0, result.output

    assert list(loads) == ["deterministic", "mc_dropout"]
    for method, (patients, cases) in loads.items():
        assert [sample.patient_id for sample, _ in cases] == patients
        assert [prediction.patient_id for _, prediction in cases] == patients
        assert {prediction.method for _, prediction in cases} == {method}


@pytest.mark.usefixtures("without_figures")
def test_a_network_without_record_makes_the_cost_unknown(
    predicted, run, evaluate, tmp_path, mlruns, other_mlruns
):
    here, there = record(mlruns, epoch_seconds=[60]), record(other_mlruns, epoch_seconds=[60])
    evaluate(predicted(f"predict.runs=[{here}]", method="deterministic", run_id="base"))
    evaluate(predicted(f"predict.runs=[{here},{there}]", method="ensemble"))
    result = run("report")

    assert result.exit_code == 0, result.output
    folder = only_report(tmp_path)
    hours = pd.read_csv(folder / "tables/cost.csv").set_index("model")["training_hours"]
    assert hours["U-Net base"] == pytest.approx(60 / 3600)
    assert pd.isna(hours["Ensemble (M=30)"])  # nunca la suma de solo una parte
    assert "Falta parte del costo" in (folder / "report.md").read_text(encoding="utf-8")


@pytest.mark.usefixtures("without_figures")
def test_repeated_evaluations_are_solved_by_choosing(predicted, run, evaluate, tmp_path):
    source = predicted(method="deterministic")
    first, second = evaluate(source), evaluate(source)
    result = run("report")
    assert result.exit_code == 1
    assert first in result.output
    assert second in result.output
    assert not (tmp_path / "results" / "report").exists()

    result = run("report", f"report.runs=[{second}]")
    assert result.exit_code == 0, result.output
    assert second in (only_report(tmp_path) / "report.md").read_text(encoding="utf-8")


@pytest.mark.usefixtures("without_figures")
def test_unfinished_evaluations_are_skipped_unless_asked_for(predicted, run, evaluate, tmp_path):
    base = evaluate(predicted(method="deterministic", run_id="base"))
    unfinished = evaluate(predicted())
    metrics = tmp_path / "results" / "metrics"
    (metrics / unfinished / "reliability.csv").unlink()
    (metrics / "apuntes").mkdir()

    result = run("report", f"report.runs=[{base},{unfinished}]")
    assert result.exit_code == 1
    assert "repítela con radoptima evaluate" in result.output

    result = run("report")
    assert result.exit_code == 0, result.output
    text = (only_report(tmp_path) / "report.md").read_text(encoding="utf-8")
    warnings, rest = text.split("## Tablas")
    assert f"No entra `{unfinished}`: está a medias" in warnings
    assert "No entra `apuntes`" in warnings
    assert base in rest
    assert unfinished not in rest


@pytest.mark.usefixtures("without_figures")
def test_the_test_split_is_only_used_when_asked_for(predicted, run, evaluate, tmp_path):
    evaluated = evaluate(predicted("predict.final_test=true", method="deterministic", split="test"))
    result = run("report")
    assert result.exit_code == 1
    assert "No hay evaluaciones de validation" in result.output
    result = run("report", f"report.runs=[{evaluated}]")
    assert result.exit_code == 1
    assert "es de test, no de validation" in result.output

    result = run("report", "report.split=test")
    assert result.exit_code == 0, result.output
    assert only_report(tmp_path).name.startswith("test_")


@pytest.mark.usefixtures("without_figures")
def test_evaluations_with_different_options_are_not_mixed(predicted, run, evaluate, tmp_path):
    evaluate(predicted(method="deterministic", run_id="base"))
    evaluate(predicted(), "evaluate.high_error_fraction=0.4")
    result = run("report")
    assert result.exit_code == 1
    assert "distinto evaluate.high_error_fraction" in result.output
    assert not (tmp_path / "results" / "report").exists()
