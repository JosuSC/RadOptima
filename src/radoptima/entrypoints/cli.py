"""Interfaz de línea de comandos y raíz de composición."""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Annotated

import typer
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf

import radoptima
from radoptima.data.fetch import DownloadError, fetch_openkbp, verify_openkbp
from radoptima.data.openkbp import prepare_openkbp

Overrides = Annotated[list[str] | None, typer.Argument(help="Por ejemplo: seed=1")]
ConfigDir = Annotated[Path, typer.Option(help="Carpeta de configuración")]
Resume = Annotated[str | None, typer.Option(help="run_id de la ejecución cortada")]

app = typer.Typer(no_args_is_help=True, help="RadOptima: predicción de dosis con incertidumbre.")


def load_config(config_dir: Path, overrides: list[str]) -> DictConfig:
    """Compone la configuración de Hydra con los cambios pedidos."""
    with initialize_config_dir(str(config_dir.resolve()), version_base="1.3"):
        return compose("config", overrides=overrides)


@app.command()
def version() -> None:
    """Muestra la versión instalada."""
    typer.echo(radoptima.__version__)


@app.command()
def config(
    overrides: Overrides = None,
    config_dir: ConfigDir = Path("configs"),
) -> None:
    """Muestra la configuración completa que usaría un experimento."""
    typer.echo(OmegaConf.to_yaml(load_config(config_dir, overrides or []), resolve=True))


@app.command()
def fetch(overrides: Overrides = None, config_dir: ConfigDir = Path("configs")) -> None:
    """Descarga OpenKBP y comprueba que está completo. Si se corta, repítelo y continúa."""
    _show_progress()
    settings = load_config(config_dir, overrides or [])
    dataset = settings.dataset
    target = _raw_folder(settings)
    try:
        fetch_openkbp(target, dataset.repo, dataset.revision)
        verify_openkbp(target, dataset.revision, dataset.splits)
    except DownloadError as error:
        typer.echo(f"Descarga incompleta: {error}", err=True)
        raise typer.Exit(1) from error
    typer.echo(f"OpenKBP completo en {target}: {dict(dataset.splits)}")


@app.command()
def prepare(overrides: Overrides = None, config_dir: ConfigDir = Path("configs")) -> None:
    """Convierte los pacientes de OpenKBP al formato del proyecto. Salta los ya convertidos."""
    _show_progress()
    settings = load_config(config_dir, overrides or [])
    dataset = settings.dataset
    processed = Path(settings.paths.data) / "processed"
    try:
        prepare_openkbp(_raw_folder(settings), processed, dataset.splits, dataset.grid)
    except ValueError as error:
        typer.echo(f"{error}. ¿Terminó la descarga (radoptima fetch)?", err=True)
        raise typer.Exit(1) from error
    typer.echo(f"Pacientes preparados en {processed}: {dict(dataset.splits)}")


@app.command()
def analyze(
    overrides: Overrides = None,
    config_dir: ConfigDir = Path("configs"),
) -> None:
    """Analiza estructuras y volúmenes de los pacientes y dosis de train y validation."""
    from radoptima.data.analysis import (
        analyze_samples,
        iter_prepared_samples,
        save_exploratory_analysis,
    )
    from radoptima.reporting.exploratory import generate_exploratory_report

    _show_progress()
    settings = load_config(config_dir, overrides or [])
    processed = Path(settings.paths.data) / "processed"
    try:
        analysis = analyze_samples(iter_prepared_samples(processed))
    except ValueError as error:
        typer.echo(f"{processed}: {error}. ¿Falta ejecutar `radoptima prepare`?", err=True)
        raise typer.Exit(1) from error

    output_directory = Path(settings.paths.results) / "exploratory_analysis"
    save_exploratory_analysis(analysis, output_directory / "tables")
    generate_exploratory_report(analysis, output_directory)

    typer.echo(f"Análisis de {len(analysis.patient_metrics)} pacientes en {output_directory}")


@app.command()
def train(
    overrides: Overrides = None, config_dir: ConfigDir = Path("configs"), resume: Resume = None
) -> None:
    """Entrena la U-Net. Si se corta, continúa con `--resume <run_id>`."""
    # PyTorch tarda en cargarse y los demás comandos no lo necesitan
    from radoptima.entrypoints.training import resume_training, start_training

    settings, run_id = _launch(overrides, config_dir, resume, start_training, resume_training)
    typer.echo(f"Entrenamiento terminado: {Path(settings.paths.checkpoints) / run_id}")


@app.command()
def predict(
    overrides: Overrides = None, config_dir: ConfigDir = Path("configs"), resume: Resume = None
) -> None:
    """Predice la dosis y su incertidumbre. Si se corta, continúa con `--resume <run_id>`."""
    from radoptima.entrypoints.prediction import resume_prediction, start_prediction

    settings, run_id = _launch(overrides, config_dir, resume, start_prediction, resume_prediction)
    typer.echo(f"Predicciones: {Path(settings.paths.results) / 'predictions' / run_id}")


@app.command()
def calibrate(overrides: Overrides = None, config_dir: ConfigDir = Path("configs")) -> None:
    """Recalibra la incertidumbre de una predicción guardada, ajustando en validación."""
    from radoptima.entrypoints.calibration import start_calibration

    settings, run_id = _launch(overrides, config_dir, None, start_calibration)
    typer.echo(f"Predicciones: {Path(settings.paths.results) / 'predictions' / run_id}")


@app.command()
def evaluate(overrides: Overrides = None, config_dir: ConfigDir = Path("configs")) -> None:
    """Mide la exactitud y la incertidumbre de una predicción guardada. No usa la red."""
    from radoptima.entrypoints.evaluation import start_evaluation

    settings, run_id = _launch(overrides, config_dir, None, start_evaluation)
    typer.echo(f"Métricas: {Path(settings.paths.results) / 'metrics' / run_id}")


@app.command()
def report(overrides: Overrides = None, config_dir: ConfigDir = Path("configs")) -> None:
    """Reúne las evaluaciones guardadas en las tablas y figuras del informe."""
    from radoptima.entrypoints.report import start_report

    settings, name = _launch(overrides, config_dir, None, start_report)
    typer.echo(f"Informe: {Path(settings.paths.results) / 'report' / name / 'report.md'}")


def _launch(
    overrides: list[str] | None,
    config_dir: Path,
    resume: str | None,
    start_stage: Callable[[DictConfig], str],
    resume_stage: Callable[[DictConfig, str], str] | None = None,
) -> tuple[DictConfig, str]:
    """Empieza o continúa una etapa, y explica los errores de configuración sin más detalles."""
    _show_progress()
    settings = load_config(config_dir, overrides or [])
    if resume and any(not override.startswith("paths.") for override in overrides or []):
        typer.echo("Al continuar se usa la configuración con la que empezó: quita los cambios")
        raise typer.Exit(1)
    try:
        return settings, resume_stage(settings, resume) if resume else start_stage(settings)
    except KeyboardInterrupt:
        raise typer.Exit(130) from None
    except ValueError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(1) from error


def _raw_folder(settings: DictConfig) -> Path:
    return Path(settings.paths.data) / "raw" / "open-kbp"


def _show_progress() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
