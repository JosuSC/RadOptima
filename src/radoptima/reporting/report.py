"""El documento del informe: guarda las tablas y las figuras, y explica cada una (SPEC-015)."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.figure import Figure

from radoptima.contracts import DosePrediction, PatientSample
from radoptima.reporting import figures
from radoptima.reporting.results import Evaluation, Results, choose_patients
from radoptima.reporting.tables import Table, build_tables
from radoptima.reporting.visualization import plot_axial_patients

# Lee unos pacientes con su predicción, o da `None` si no están en este ordenador
CaseLoader = Callable[
    [Evaluation, Sequence[str]], list[tuple[PatientSample, DosePrediction]] | None
]

_SPLITS = {"validation": "validación", "test": "test"}
_CAPTIONS = {
    "02_error_vs_uncertainty": (
        "Error e incertidumbre",
        "Arriba, un punto por paciente; los de error alto, rellenos. Abajo, los vóxeles de cada "
        "paciente se reparten en 20 grupos según su `σ`, y se dibuja el error medio de cada grupo. "
        "Si `σ` avisa de dónde falla, la curva sube; si además tiene el tamaño correcto, sigue la "
        "línea de puntos (con pocas muestras, solo de forma aproximada).",
    ),
    "03_calibration": (
        "Calibración",
        "Porcentaje de vóxeles cuya dosis real cae en el intervalo, frente al prometido. En la "
        "diagonal está lo ideal; la línea de puntos es lo que consigue un método perfecto con esas "
        "muestras, sin recalibrar.",
    ),
    "04_rejection": (
        "Curvas de rechazo",
        "Error medio de los vóxeles que quedan al descartar los más inciertos. Cuanto más cerca "
        "de la curva ideal, mejor; una incertidumbre sin información se queda en la línea de "
        "puntos. AUSE es el área entre la curva y la ideal: 0 es lo mejor.",
    ),
    "06_perturbations": (
        "Respuesta a perturbaciones",
        "`σ` media según la intensidad de cada perturbación, con su intervalo de confianza del "
        "95 %. Los pacientes son los mismos en todos los niveles.",
    ),
}


def write_report(
    results: Results,
    load_cases: CaseLoader,
    folder: Path,
    warnings: Sequence[str],
    provenance: Mapping[str, str],
) -> None:
    """Escribe el informe en `folder`, que no debe existir: nunca se mezclan dos informes."""
    tables = build_tables(results)  # si algo falla, no queda ninguna carpeta a medias
    chosen = choose_patients(results.baseline)
    folder.mkdir(parents=True)
    (folder / "tables").mkdir()
    (folder / "figures").mkdir()

    for table in tables:
        path = folder / "tables" / f"{table.name}.csv"
        table.data.to_csv(path, index=False, encoding="utf-8", lineterminator="\n")
    missing, drawn = _draw_patients(results, load_cases, chosen, folder)
    for name, figure in _figures(results):
        _save(figure, folder, name)
        drawn[name] = _figure(name, *_CAPTIONS[name])
    warnings = [*warnings, *missing, *_warnings(results)]
    text = _document(results, tables, drawn, chosen, warnings, provenance)
    (folder / "report.md").write_text(text, encoding="utf-8", newline="\n")


def _figures(results: Results) -> list[tuple[str, Figure]]:
    """Las que salen de las tablas de `evaluate`, si hay con qué hacerlas."""
    made = []
    if results.methods:
        made += [
            ("02_error_vs_uncertainty", figures.plot_error_vs_uncertainty(results)),
            ("03_calibration", figures.plot_calibration(results)),
            ("04_rejection", figures.plot_rejection(results)),
        ]
    if any(e.perturbation for e in results.evaluations):
        made.append(("06_perturbations", figures.plot_perturbations(results)))
    return made


def _draw_patients(
    results: Results, load_cases: CaseLoader, chosen: Mapping[str, str], folder: Path
) -> tuple[list[str], dict[str, str]]:
    """Guarda los cortes y las curvas DVH. Devuelve los avisos y las secciones del documento."""
    drawn, missing = {}, []
    names = list(chosen)
    for evaluation in results.clean:
        cases = load_cases(evaluation, list(chosen.values()))
        if cases is None:
            missing.append(evaluation.name)
            continue
        name = f"01_patients_{evaluation.slug}"
        _save(plot_axial_patients(cases, names=names), folder, name)
        drawn[name] = _figure(
            name,
            f"Pacientes: {evaluation.name}",
            "Un corte de cada paciente, con las mismas escalas y los mismos milímetros en todas "
            "las filas. D e I son la derecha y la izquierda del paciente.",
        )
        if evaluation.calibration is None:  # recalibrar no cambia la dosis predicha
            name = f"05_dvh_{evaluation.slug}"
            _save(figures.plot_dvh(cases, names), folder, name)
            drawn[name] = _figure(
                name,
                f"Curvas DVH: {evaluation.name}",
                "Porcentaje de cada estructura que recibe al menos cada dosis. No llevan bandas de "
                "incertidumbre: con la `σ` de cada vóxel no se pueden calcular (SPEC-015, §3).",
            )
    if not missing:
        return [], drawn
    return [
        "No están los cortes ni las curvas DVH de " + ", ".join(missing) + ": los datos o las "
        "predicciones no están en este ordenador."
    ], drawn


def _warnings(results: Results) -> list[str]:
    """Lo que hay que saber para no sacar conclusiones equivocadas."""
    found = []
    if results.split == "validation" and any(e.calibration for e in results.uncertain):
        found.append(
            "Las recalibraciones se ajustan con validación, y aquí se miden con esos mismos "
            "pacientes: su cobertura es optimista. La buena es la del test."
        )
    trained = {
        gpu
        for e in results.clean
        if e.cost.training_gpu
        for gpu in e.cost.training_gpu.split(" + ")
    }
    if len(trained) > 1:
        found.append(
            f"Se entrenó en GPU distintas ({', '.join(sorted(trained))}): los tiempos de "
            "entrenamiento no se pueden comparar."
        )
    predicted = {e.cost.inference_gpu for e in results.clean if e.cost.inference_gpu}
    if len(predicted) > 1:
        found.append(
            f"Se predijo en GPU distintas ({', '.join(sorted(predicted))}): los tiempos de "
            "inferencia no se pueden comparar."
        )
    # MC Dropout y TTA usan una sola red: si no es la de la línea base, se comparan dos redes
    for evaluation in results.methods:
        if len(evaluation.networks) == 1 and evaluation.networks != results.baseline.networks:
            found.append(
                f"{evaluation.name} no usa la red de la línea base: la diferencia entre los dos no "
                "se debe solo al método."
            )
    return found


def _document(
    results: Results,
    tables: Sequence[Table],
    drawn: Mapping[str, str],
    chosen: Mapping[str, str],
    warnings: Sequence[str],
    provenance: Mapping[str, str],
) -> str:
    n_patients = len(results.baseline.patients)
    lines = [
        f"# Resultados en {_SPLITS.get(results.split, results.split)}",
        "",
        f"{n_patients} pacientes de OpenKBP. Todo es un análisis de investigación, sin evaluación "
        "clínica.",
        "",
    ]
    if warnings:
        lines += ["**Atención**", "", *[f"- {warning}" for warning in warnings], ""]
    lines += ["## Tablas", ""]
    for table in tables:
        lines += [f"### {table.title}", "", *_markdown(table.display), "", table.note, ""]
    lines += [
        "## Figuras",
        "",
        "Los pacientes de los cortes y de las curvas DVH se eligen con el error de "
        f"{results.baseline.name}: " + "; ".join(f"{k}, `{v}`" for k, v in chosen.items()) + ".",
        "",
        *[drawn[name] for name in sorted(drawn)],
        "## De dónde salen",
        "",
        *[f"- **{name}:** {value}" for name, value in provenance.items()],
        "",
        *_markdown(_used(results)),
        "",
    ]
    return "\n".join(lines)


def _used(results: Results) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Evaluación": f"`{e.run_id}`",
                "Modelo": e.name,
                "Perturbación": f"{e.perturbation} = {e.level:g}" if e.perturbation else "",
                "Redes": ", ".join(f"`{network}`" for network in e.networks),
            }
            for e in results.evaluations
        ]
    )


def _figure(name: str, title: str, caption: str) -> str:
    return f"### {title}\n\n![{title}](figures/{name}.png)\n\n{caption}\n"


def _save(figure: Figure, folder: Path, name: str) -> None:
    for extension in ("png", "pdf"):
        figure.savefig(folder / "figures" / f"{name}.{extension}", dpi=200)
        figure.set_layout_engine("none")  # el PDF conserva la disposición, sin calcularla otra vez
    plt.close(figure)


def _markdown(table: pd.DataFrame) -> list[str]:
    rows = [table.columns, ["---"] * len(table.columns), *table.itertuples(index=False)]
    return ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
