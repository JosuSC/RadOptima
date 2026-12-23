"""Semillas: el único sitio donde se fija la aleatoriedad de una ejecución."""

from __future__ import annotations

import random

import numpy as np


def seed_everything(seed: int) -> np.random.Generator:
    """Fija las semillas globales y devuelve un generador propio para el código nuevo."""
    random.seed(seed)
    np.random.seed(seed)
    return np.random.default_rng(seed)
