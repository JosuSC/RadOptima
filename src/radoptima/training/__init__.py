"""Fase 2: bucle de entrenamiento, pérdida y checkpoints reanudables."""

from radoptima.training.loop import BEST, LAST, EpochReport, TrainingSettings, fit

__all__ = ["BEST", "LAST", "EpochReport", "TrainingSettings", "fit"]
