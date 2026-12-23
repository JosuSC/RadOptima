"""Adaptadores de registro de experimentos (P6)."""

import os

# MLflow envía estadísticas de uso por defecto; aquí todo se queda en local (ADR-007).
# Debe fijarse antes de importar mlflow.
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
