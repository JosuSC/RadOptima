"""Interfaces que el núcleo necesita. Cada implementación debe pasar sus tests de contrato."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from radoptima.domain.contracts import Case, Evaluation, Plan, PlanParameters


@runtime_checkable
class DatasetAdapter(Protocol):
    """P1: traduce un dataset al contrato `Case`."""

    def list_cases(self) -> list[str]:
        """Devuelve los identificadores disponibles."""
        ...

    def load(self, case_id: str) -> Case:
        """Carga un caso desde los datos originales."""
        ...


@runtime_checkable
class CaseStore(Protocol):
    """P2: guarda y recupera casos ya convertidos."""

    def save(self, case: Case, variant: str) -> None:
        """Guarda un caso en la resolución `variant`."""
        ...

    def load(self, case_id: str, variant: str = "full") -> Case:
        """Recupera un caso."""
        ...

    def exists(self, case_id: str, variant: str) -> bool:
        """Indica si el caso está guardado."""
        ...


@runtime_checkable
class Optimizer(Protocol):
    """P3: calcula planes. Nunca lanza una excepción por infactibilidad."""

    def optimize(self, case: Case, params: PlanParameters, warm_start: Plan | None = None) -> Plan:
        """Optimiza la fluencia de un caso con los parámetros θ."""
        ...

    def optimize_batch(
        self, case: Case, candidates: Sequence[PlanParameters], warm_start: Plan | None = None
    ) -> tuple[Plan, ...]:
        """Optimiza varios θ del mismo caso y devuelve un plan por θ, en el mismo orden.

        Los θ comparten funciones y estructuras; solo cambian los pesos y las dosis. Todos parten
        de `warm_start`, si se da.
        """
        ...


@runtime_checkable
class Evaluator(Protocol):
    """P4: puntúa un plan. Es una función pura."""

    def evaluate(self, case: Case, plan: Plan) -> Evaluation:
        """Calcula DVH, métricas, criterios y la puntuación `S`."""
        ...


@runtime_checkable
class Agent(Protocol):
    """P5: decide la siguiente acción a partir de una observación."""

    def act(self, observation: Any) -> Any:
        """Devuelve una acción."""
        ...


@runtime_checkable
class RunTracker(Protocol):
    """P6: registra una ejecución (C8)."""

    def start_run(self, config: Mapping[str, Any], tags: Mapping[str, str]) -> None:
        """Abre una ejecución con su configuración y sus etiquetas."""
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
