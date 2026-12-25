"""Interfaz de línea de comandos y raíz de composición."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf

import radoptima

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
    overrides: Annotated[list[str] | None, typer.Argument(help="Por ejemplo: seed=1")] = None,
    config_dir: Annotated[Path, typer.Option(help="Carpeta de configuración")] = Path("configs"),
) -> None:
    """Muestra la configuración completa que usaría un experimento."""
    typer.echo(OmegaConf.to_yaml(load_config(config_dir, overrides or []), resolve=True))
