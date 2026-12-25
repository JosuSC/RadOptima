"""C7: contrato de `RunTracker`, con la implementación de MLflow."""

import pytest

from radoptima.tracking.mlflow_tracker import MlflowRunTracker, flatten
from radoptima.tracking.protocol import RunTracker


def test_flatten_nested_config():
    assert dict(flatten({"a": {"b": 1, "c": {"d": 2}}, "e": 3})) == {"a.b": 1, "a.c.d": 2, "e": 3}


def test_run_is_stored_with_config_commit_metrics_and_artifacts(tmp_path):
    tracker = MlflowRunTracker(tmp_path / "runs", "prueba")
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


def test_mlflow_telemetry_is_disabled():
    # Se mira la variable y no `is_telemetry_disabled`, que siempre es cierta dentro de pytest.
    from mlflow.environment_variables import MLFLOW_DISABLE_TELEMETRY

    assert MLFLOW_DISABLE_TELEMETRY.get()
