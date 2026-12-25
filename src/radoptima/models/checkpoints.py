"""Guardado y carga de redes entrenadas (T-014, SPEC-006)."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from radoptima.models.unet import UNet3D


@dataclass(frozen=True)
class Checkpoint:
    """Una red guardada. `training_state` es lo que el entrenamiento necesita para reanudar."""

    model: UNet3D
    epoch: int
    training_state: Mapping[str, Any]


def save_checkpoint(
    path: Path, model: UNet3D, epoch: int, training_state: Mapping[str, Any] | None = None
) -> None:
    """Guarda la red; un corte nunca estropea el checkpoint anterior.

    `training_state` solo admite tensores, números, textos, listas y diccionarios: es lo único que
    se puede leer después sin ejecutar código.
    """
    content = {
        "architecture": model.architecture,
        "weights": model.state_dict(),
        "epoch": epoch,
        "training_state": dict(training_state or {}),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        torch.save(content, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def load_checkpoint(path: Path, device: str | torch.device = "cpu") -> Checkpoint:
    """Reconstruye la red en `device` y en modo evaluación, lista para predecir."""
    content = torch.load(path, map_location=device, weights_only=True)
    model = UNet3D(**content["architecture"]).to(device)
    model.load_state_dict(content["weights"])
    model.eval()
    return Checkpoint(model, content["epoch"], content["training_state"])
