"""Semillas: el único sitio donde se fija la aleatoriedad de una ejecución."""

from __future__ import annotations

import random

import numpy as np
import torch


def seed_everything(seed: int) -> np.random.Generator:
    """Fija las semillas globales y devuelve un generador propio para el código nuevo."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # también las de todas las GPU
    return np.random.default_rng(seed)


def derive_seed(*parts: int) -> int:
    """Semilla propia de una parte de la ejecución, como `(semilla, época)`."""
    return int(np.random.SeedSequence(parts).generate_state(1)[0])
