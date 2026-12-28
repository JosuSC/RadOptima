"""Registro de ejecuciones en MLflow local (C7, ADR-004)."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import yaml
from mlflow.tracking import MlflowClient

DATABASE = "mlflow.db"


def flatten(config: Mapping[str, Any], prefix: str = "") -> Iterator[tuple[str, Any]]:
    """Aplana una configuración anidada: `{"a": {"b": 1}}` pasa a `("a.b", 1)`."""
    for key, value in config.items():
        name = f"{prefix}{key}"
        if isinstance(value, Mapping):
            yield from flatten(value, f"{name}.")
        else:
            yield name, value


class MlflowRunTracker:
    """Guarda cada ejecución en una base SQLite local, sin cuentas ni nube."""

    def __init__(self, directory: Path, experiment: str) -> None:
        self._directory = directory.resolve()
        self._directory.mkdir(parents=True, exist_ok=True)
        self._client = MlflowClient(_address(self._directory))
        found = self._client.get_experiment_by_name(experiment)
        self._experiment_id = (
            found.experiment_id
            if found
            else self._client.create_experiment(
                experiment, artifact_location=(self._directory / "artifacts").as_uri()
            )
        )
        self._run_id: str | None = None

    @property
    def run_id(self) -> str:
        """Identificador de la ejecución abierta."""
        if self._run_id is None:
            raise RuntimeError("No hay ninguna ejecución abierta")
        return self._run_id

    def start_run(self, config: Mapping[str, Any], tags: Mapping[str, str]) -> None:
        """Abre una ejecución y guarda la configuración como parámetros y como YAML."""
        self._require_closed()
        run = self._client.create_run(self._experiment_id, tags=dict(tags))
        self._run_id = run.info.run_id
        for name, value in flatten(config):
            self._client.log_param(self.run_id, name, value)
        text = yaml.safe_dump(dict(config), allow_unicode=True, sort_keys=False)
        self._client.log_text(self.run_id, text, "config.yaml")

    def resume_run(self, run_id: str, tags: Mapping[str, str]) -> None:
        """Vuelve a abrir una ejecución cortada; conserva lo que ya tenía registrado."""
        self._require_closed()
        self._client.update_run(run_id, status="RUNNING")
        for name, value in tags.items():
            self._client.set_tag(run_id, name, value)
        self._run_id = run_id

    def log_metrics(self, metrics: Mapping[str, float], step: int | None = None) -> None:
        """Registra métricas."""
        for name, value in metrics.items():
            self._client.log_metric(self.run_id, name, value, step=step)

    def log_artifact(self, path: Path) -> None:
        """Adjunta un archivo a la ejecución."""
        self._client.log_artifact(self.run_id, str(path))

    def end_run(self, status: str) -> None:
        """Cierra la ejecución (`FINISHED`, `FAILED` o `KILLED`)."""
        self._client.set_terminated(self.run_id, status)
        self._run_id = None

    def _require_closed(self) -> None:
        if self._run_id is not None:
            raise RuntimeError("Ya hay una ejecución abierta")


class MlflowReader:
    """Lee las métricas de un registro que ya existe, sin escribir en él."""

    def __init__(self, directory: Path) -> None:
        if not (directory / DATABASE).is_file():  # MLflow crearía uno vacío
            raise ValueError(f"No hay ningún registro de MLflow en {directory}")
        self._client = MlflowClient(_address(directory.resolve()))

    def history(self, run_id: str, name: str) -> list[float]:
        """Todos los valores de una métrica; ninguno si este registro no tiene la ejecución."""
        return [metric.value for metric in self._client.get_metric_history(run_id, name)]


def _address(directory: Path) -> str:
    return f"sqlite:///{(directory / DATABASE).as_posix()}"
