"""Interfaz `RunTracker` (C7): cualquier registro de experimentos debe cumplirla."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class RunTracker(Protocol):
    """Registra una ejecución: configuración, etiquetas, métricas y artefactos."""

    @property
    def run_id(self) -> str:
        """Identificador de la ejecución abierta; nombra también sus carpetas."""
        ...

    def start_run(self, config: Mapping[str, Any], tags: Mapping[str, str]) -> None:
        """Abre una ejecución con su configuración y sus etiquetas."""
        ...

    def resume_run(self, run_id: str, tags: Mapping[str, str]) -> None:
        """Vuelve a abrir una ejecución cortada, para seguir registrando en ella."""
        ...

    def log_metrics(self, metrics: Mapping[str, float], step: int | None = None) -> None:
        """Registra métricas."""
        ...

    def log_artifact(self, path: Path) -> None:
        """Adjunta un archivo."""
        ...

    def end_run(self, status: str) -> None:
        """Cierra la ejecución con su estado final."""
        ...
