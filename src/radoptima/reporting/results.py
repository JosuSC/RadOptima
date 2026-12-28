"""Las evaluaciones guardadas que entran en un informe: cómo se nombran, ordenan y comprueban.

Solo trabaja con tablas ya leídas; buscarlas en el disco es tarea de `entrypoints` (SPEC-015).
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from itertools import pairwise

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from radoptima.contracts import STRUCTURES

BASELINE = "deterministic"
# En el orden del informe (guía, §5.5), con la letra de su número de muestras (guía, §4.1)
METHODS = {
    BASELINE: ("U-Net base", ""),
    "mc_dropout": ("MC Dropout", "T"),
    "ensemble": ("Ensemble", "M"),
    "bagging": ("Bagging", "M"),
    "tta": ("TTA", "K"),
}
CALIBRATIONS = {"conformal": "conformal", "scaling": "escalado"}
SCORES = {"body": "en el cuerpo", "structures": "en los PTV y los órganos"}
PERTURBATIONS = {
    "ct_noise": "Ruido en la TC (desviación típica)",
    "drop_oars": "Órganos borrados",
    "shift_targets": "PTV desplazados (mm)",
}


@dataclass(frozen=True)
class Cost:
    """Lo que cuesta un método, sumando todas sus redes. `None` es que no se sabe."""

    n_networks: int
    training_hours: float | None = None
    training_memory_gb: float | None = None
    training_gpu: str | None = None
    seconds_per_patient: float | None = None
    inference_memory_gb: float | None = None
    inference_gpu: str | None = None


@dataclass(frozen=True, eq=False)
class Evaluation:
    """Una predicción evaluada. `patients` es su `per_patient.csv`, con el paciente como índice."""

    run_id: str
    method: str
    n_samples: int
    patients: pd.DataFrame
    cost: Cost
    calibration: str | None = None
    perturbation: str | None = None
    level: float | None = None
    networks: tuple[str, ...] = ()
    rejection: pd.DataFrame | None = None
    reliability: pd.DataFrame | None = None

    @property
    def name(self) -> str:
        """Como aparece en el informe: `Ensemble (M=5) + conformal`."""
        method, letter = METHODS.get(self.method, (self.method, "N"))
        name = f"{method} ({letter}={self.n_samples})" if letter else method
        if self.calibration is None:
            return name
        return f"{name} + {CALIBRATIONS.get(self.calibration, self.calibration)}"

    @property
    def slug(self) -> str:
        """El nombre, para un archivo: `ensemble_5_conformal`."""
        parts = [self.method, None if self.method == BASELINE else self.n_samples, self.calibration]
        return "_".join(str(part) for part in parts if part is not None)

    @property
    def what(self) -> tuple[str, int, str | None, str | None, float | None]:
        """Lo que se midió. En un informe no puede haber dos evaluaciones de lo mismo."""
        return self.method, self.n_samples, self.calibration, self.perturbation, self.level


@dataclass(frozen=True, eq=False)
class PerturbationSeries:
    """La puntuación de los mismos pacientes (filas) en cada nivel (columnas), desde el 0."""

    evaluation: Evaluation
    perturbation: str
    levels: NDArray[np.float64]
    scores: NDArray[np.float64]


@dataclass(frozen=True, eq=False)
class Results:
    """Todas las evaluaciones de un informe, en orden y comprobadas."""

    split: str
    evaluations: Sequence[Evaluation]
    score: str
    levels: Sequence[float]
    high_error_fraction: float
    resamples: int
    baseline: Evaluation = field(init=False)

    def __post_init__(self) -> None:
        if self.score not in SCORES:
            raise ValueError(f"report.score: «{self.score}» no es {' ni '.join(SCORES)}")
        ordered = sorted(self.evaluations, key=_position)
        for first, second in pairwise(ordered):
            if first.what == second.what:
                raise ValueError(
                    f"Hay dos evaluaciones de lo mismo, {_describe(first)}: {first.run_id} y "
                    f"{second.run_id}. Elige las que quieras con report.runs=[<run_id>,…]"
                )
        models: dict[tuple[str, int], Evaluation] = {}
        for evaluation in ordered:
            first = models.setdefault((evaluation.method, evaluation.n_samples), evaluation)
            if set(evaluation.networks) != set(first.networks):
                raise ValueError(
                    f"{first.run_id} ({_describe(first)}) y {evaluation.run_id} "
                    f"({_describe(evaluation)}) usan redes distintas: no se pueden comparar. Elige "
                    "las que quieras con report.runs=[<run_id>,…]"
                )
        baselines = [e for e in ordered if e.method == BASELINE and e.perturbation is None]
        if not baselines:
            raise ValueError(
                f"Falta la evaluación de la línea base ({BASELINE}) en {self.split}: todo se "
                "compara con ella"
            )
        baseline = baselines[0]
        object.__setattr__(self, "evaluations", tuple(ordered))
        object.__setattr__(self, "baseline", baseline)
        for evaluation in self.clean:
            different = set(baseline.patients.index) ^ set(evaluation.patients.index)
            if different:
                raise ValueError(
                    f"{evaluation.run_id} y {baseline.run_id} no tienen los mismos pacientes: "
                    f"{', '.join(sorted(different))}"
                )
        for evaluation in ordered:
            if evaluation.method != BASELINE and self.column not in evaluation.patients:
                raise ValueError(
                    f"report.score: {evaluation.run_id} no tiene la puntuación «{self.score}»"
                )

    @property
    def column(self) -> str:
        """Columna de la puntuación de incertidumbre de cada paciente."""
        return f"score.{self.score}"

    @property
    def clean(self) -> list[Evaluation]:
        """Las de entradas sin perturbar, recalibradas o no."""
        return [e for e in self.evaluations if e.perturbation is None]

    @property
    def uncertain(self) -> list[Evaluation]:
        """Las de entradas sin perturbar que tienen incertidumbre, recalibradas o no."""
        return [e for e in self.clean if e.method != BASELINE]

    @property
    def methods(self) -> list[Evaluation]:
        """Una por método con incertidumbre, sin recalibrar."""
        return [e for e in self.uncertain if e.calibration is None]

    def recalibrated(self, method: Evaluation) -> list[Evaluation]:
        """Las recalibraciones de un método."""
        return [
            e
            for e in self.uncertain
            if e.calibration and (e.method, e.n_samples) == (method.method, method.n_samples)
        ]

    def perturbation_series(self) -> Iterator[PerturbationSeries]:
        """Una curva por método y perturbación, con los mismos pacientes en todos sus niveles."""
        perturbed = [e for e in self.evaluations if e.perturbation is not None]
        clean = {(e.method, e.n_samples): e for e in self.methods}
        # `dict` conserva el orden de las evaluaciones y quita los repetidos
        for method, n_samples, kind in dict.fromkeys(
            (e.method, e.n_samples, e.perturbation) for e in perturbed
        ):
            series = [
                e
                for e in perturbed
                if (e.method, e.n_samples, e.perturbation) == (method, n_samples, kind)
            ]
            if (method, n_samples) not in clean:
                raise ValueError(
                    f"{series[0].run_id}: falta la evaluación sin perturbar de {series[0].name}"
                )
            start = clean[method, n_samples]
            patients = series[0].patients.index
            for evaluation in series:
                if set(evaluation.patients.index) != set(patients):
                    raise ValueError(
                        f"{evaluation.run_id} y {series[0].run_id} no tienen los mismos pacientes"
                    )
            yield PerturbationSeries(
                evaluation=start,
                perturbation=kind,
                levels=np.array([0, *(e.level for e in series)], dtype=float),
                scores=np.column_stack(
                    [e.patients.loc[patients, self.column] for e in (start, *series)]
                ),
            )


def choose_patients(baseline: Evaluation) -> dict[str, str]:
    """Los pacientes de las figuras, con una regla fija para no escoger los que quedan bien.

    El difícil es el de mayor *dose score*; el típico, el más cercano a la mediana; y el de
    estructuras faltantes, al que le faltan más. Los empates los gana el más cercano a la mediana.
    """
    error = baseline.patients["dose_score"]
    table = pd.DataFrame(
        {
            "error": error,
            "distance": (error - error.median()).abs(),
            "missing": len(STRUCTURES) - _present_structures(baseline.patients),
        }
    ).sort_index()
    chosen = {"difícil": table["error"].idxmax()}
    rest = table.drop(index=chosen["difícil"]).sort_values("distance", kind="stable")
    if len(rest):
        chosen = {"típico": rest.index[0], **chosen}
        rest = rest.iloc[1:].sort_values("missing", ascending=False, kind="stable")
    if len(rest) and rest["missing"].iloc[0] > 0:
        chosen["estructuras faltantes"] = rest.index[0]
    return chosen


def _present_structures(patients: pd.DataFrame) -> pd.Series:
    """Una estructura presente tiene métricas DVH; una que falta, no (C6)."""
    columns = [patients.filter(regex=rf"^dvh/{name}\.").notna().any(axis=1) for name in STRUCTURES]
    return sum(column.astype(int) for column in columns)


def _position(evaluation: Evaluation) -> tuple:
    order = list(METHODS)
    known = evaluation.method in METHODS
    return (
        evaluation.perturbation or "",
        order.index(evaluation.method) if known else len(order),
        evaluation.method,
        evaluation.n_samples,
        evaluation.calibration or "",
        evaluation.level or 0,
        evaluation.run_id,
    )


def _describe(evaluation: Evaluation) -> str:
    if evaluation.perturbation is None:
        return evaluation.name
    return f"{evaluation.name} con {evaluation.perturbation}={evaluation.level:g}"


__all__ = [
    "BASELINE",
    "CALIBRATIONS",
    "METHODS",
    "PERTURBATIONS",
    "SCORES",
    "Cost",
    "Evaluation",
    "PerturbationSeries",
    "Results",
    "choose_patients",
]
