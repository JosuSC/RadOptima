"""C7: contrato de `RunTracker`, con la implementación de MLflow."""

import pytest

from radoptima.tracking.mlflow_tracker import MlflowReader, MlflowRunTracker, flatten
from radoptima.tracking.protocol import RunTracker


def test_flatten_nested_config():
    assert dict(flatten({"a": {"b": 1, "c": {"d": 2}}, "e": 3})) == {"a.b": 1, "a.c.d": 2, "e": 3}


def test_run_is_stored_with_config_commit_metrics_and_artifacts(tmp_path, mlruns):
    tracker = MlflowRunTracker(mlruns, "prueba")
    assert isinstance(tracker, RunTracker)
    table = tmp_path / "per_patient.csv"
    table.write_text("patient_id,dose_score\npt_1,2.5\n", encoding="utf-8")

    tracker.start_run({"seed": 7, "model": {"dropout": 0.2}}, {"git_commit": "abc"})
    with pytest.raises(RuntimeError, match="abierta"):
        tracker.start_run({}, {})
    run_id = tracker.run_id
    tracker.log_metrics({"dose_score": 2.5}, step=1)
    tracker.log_artifact(table)
    tracker.end_run("FINISHED")

    run = tracker._client.get_run(run_id)
    assert run.data.params == {"seed": "7", "model.dropout": "0.2"}
    assert run.data.tags["git_commit"] == "abc"
    assert run.data.metrics == {"dose_score": 2.5}
    assert run.info.status == "FINISHED"
    assert {item.path for item in tracker._client.list_artifacts(run_id)} == {
        "config.yaml",
        "per_patient.csv",
    }
    with pytest.raises(RuntimeError, match="ninguna"):
        tracker.log_metrics({"dose_score": 1.0})


def test_run_can_be_reopened(mlruns):
    first = MlflowRunTracker(mlruns, "prueba")
    first.start_run({"seed": 7}, {"git_commit": "abc"})
    run_id = first.run_id
    first.log_metrics({"loss": 2.0}, step=1)
    first.end_run("KILLED")

    second = MlflowRunTracker(mlruns, "prueba")
    second.resume_run(run_id, {"git_commit_resumed": "def"})
    assert second.run_id == run_id
    assert second._client.get_run(run_id).info.status == "RUNNING"
    second.log_metrics({"loss": 1.0}, step=2)
    second.end_run("FINISHED")

    run = second._client.get_run(run_id)
    assert run.info.status == "FINISHED"
    assert run.data.tags["git_commit"] == "abc"
    assert run.data.tags["git_commit_resumed"] == "def"
    assert [m.value for m in second._client.get_metric_history(run_id, "loss")] == [2.0, 1.0]


def test_mlflow_telemetry_is_disabled():
    # Se mira la variable y no `is_telemetry_disabled`, que siempre es cierta dentro de pytest.
    from mlflow.environment_variables import MLFLOW_DISABLE_TELEMETRY

    assert MLFLOW_DISABLE_TELEMETRY.get()


def test_reader_gives_every_value_of_a_metric(mlruns):
    tracker = MlflowRunTracker(mlruns, "prueba")
    tracker.start_run({}, {})
    run_id = tracker.run_id
    for epoch, seconds in enumerate((30.0, 20.0, 25.0), start=1):
        tracker.log_metrics({"epoch_seconds": seconds}, step=epoch)
    tracker.end_run("FINISHED")

    reader = MlflowReader(mlruns)
    assert reader.history(run_id, "epoch_seconds") == [30.0, 20.0, 25.0]
    assert reader.history(run_id, "gpu_memory_gb") == []
    assert reader.history("0" * 32, "epoch_seconds") == []


def test_reader_does_not_create_a_record(tmp_path):
    with pytest.raises(ValueError, match="No hay ningún registro"):
        MlflowReader(tmp_path)
    assert not list(tmp_path.iterdir())
