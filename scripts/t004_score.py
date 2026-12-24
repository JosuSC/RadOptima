"""Prueba de factibilidad (T-004): cuánto cambia la calidad del plan al cambiar los pesos.

Compara los candidatos que guarda `t004_gpu.py --save` con dos medidas: la tarjeta clínica de
PortPy (solo pulmón) y el cociente entre cada criterio clínico y su límite. Cada plan se escala
para que el 95 % del tumor reciba la dosis prescrita, como se hace en la clínica: así se comparan
los planes y no su dosis total.

Uso: uv run --group feasibility python scripts/t004_score.py Lung_Patient_10
"""

from __future__ import annotations

import contextlib
import io
import json
import sys

import numpy as np
import portpy.photon as pp
from t004_feasibility import ROOT, criteria_ratios, load_cached

SCORECARDS = {"Lung": "SC_Lung(60Gy)_2022MAAS_ExampleV2.json"}
ALIASES = {"SPINAL_CORD": "CORD", "TOTAL LUNG - GTV": "LUNGS_NOT_GTV"}


def summary(title: str, values: np.ndarray) -> None:
    """Resume una medida: la plantilla es el candidato 0."""
    print(
        f"{title}: plantilla {values[0]:.2f} | mínimo {values.min():.2f} | "
        f"máximo {values.max():.2f} | desviación {values.std():.2f}"
    )


def plan_score(table: np.ndarray, names: list[str]) -> np.ndarray:
    """Puntuación `S` de cada plan, según SPEC-003."""
    structures = np.array([name.split()[0] for name in names])
    organs = sorted(set(structures) - {"PTV", "GTV", "CTV"})
    usage = np.mean([table[:, structures == organ].mean(axis=1) for organ in organs], axis=0)
    return 100 - usage - np.clip(table - 100.1, 0, None).sum(axis=1)


def main() -> None:
    """Puntúa los candidatos y guarda la tabla."""
    patient = sys.argv[1]
    with contextlib.redirect_stdout(io.StringIO()):
        (plan, criteria, _), _ = load_cached(patient, None)
    saved = np.load(ROOT / "data" / "interim" / f"t004_{patient}_candidates.npz")
    fractions, prescription = plan.get_num_of_fractions(), plan.get_prescription()
    card = SCORECARDS.get(patient.split("_")[0])
    folder = next(iter(pp.__path__)).rsplit("photon", 1)[0]
    ratios, scores = [], []
    for dose in (plan.inf_matrix.A @ saved["x"]).T:
        solution = {"inf_matrix": plan.inf_matrix}
        d95 = float(pp.Evaluation.get_dose(solution, "PTV", 95, dose_1d=dose)) * fractions
        solution["dose_1d"] = scaled = dose * prescription / d95
        with contextlib.redirect_stdout(io.StringIO()):
            ratios.append(criteria_ratios(plan, solution, criteria))
            if card:
                path = f"{folder}config_files/scorecard/{card}"
                scores.append(
                    pp.Evaluation.get_plan_score(plan, scaled * fractions, path, alias_map=ALIASES)
                )
    names = list(ratios[0])
    table = 100 * np.array([[ratio[name] for name in names] for ratio in ratios])
    print("Porcentaje del límite de cada criterio (menos es mejor; más de 100, incumplido)")
    for name, column in zip(names, table.T, strict=True):
        print(
            f"  {name:48s} plantilla {column[0]:6.1f}  de {column.min():6.1f} a {column.max():6.1f}"
        )
    organs = [i for i, name in enumerate(names) if not name.startswith(("PTV", "GTV", "CTV"))]
    average = table[:, organs].mean(axis=1)
    failed = (table > 100.1).sum(axis=1)
    summary("Criterios incumplidos", failed.astype(float))
    summary("Media de los órganos (% del límite)", average)
    score = plan_score(table, names)
    summary("Puntuación S", score)
    best = int(np.argmax(score))
    print(f"Mejora de S sobre la plantilla: {score[best] - score[0]:.2f}", end=" | ")
    print(f"incumplidos: {failed[0]} -> {failed[best]} | mejores que la plantilla:", end=" ")
    print(f"{int((score > score[0]).sum())} de {len(score) - 1}")
    print(
        {
            str(n): round(float(f), 2)
            for n, f in zip(saved["names"], saved["factors"][:, best], strict=True)
        }
    )
    if scores:
        summary("Tarjeta clínica", np.array(scores, float))
    record = {
        "patient": patient,
        "criteria": names,
        "percent_of_limit": table.round(2).tolist(),
        "score": score.round(3).tolist(),
        "scorecard": np.round(np.array(scores, float), 3).tolist(),
    }
    output = ROOT / "results" / "t004" / "puntuaciones.jsonl"
    with output.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    main()
