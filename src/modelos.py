"""Modelos base y utilidades de entrenamiento reproducibles."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class ModeloCurvaPromedio:
    """Línea base trivial: predice la curva granulométrica promedio de entrenamiento."""

    def __init__(self) -> None:
        self.curva_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ModeloCurvaPromedio":
        self.curva_ = np.mean(y, axis=0)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.curva_ is not None, "El modelo debe entrenarse antes de predecir."
        return np.tile(self.curva_, (len(X), 1))


class ModeloCurvaMediana:
    """Línea base trivial: predice la curva granulométrica mediana de entrenamiento."""

    def __init__(self) -> None:
        self.curva_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ModeloCurvaMediana":
        self.curva_ = np.median(y, axis=0)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.curva_ is not None, "El modelo debe entrenarse antes de predecir."
        return np.tile(self.curva_, (len(X), 1))


def crear_ridge(alpha: float = 10.0) -> Pipeline:
    """Regresión Ridge multi-salida con estandarización de atributos."""
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=alpha)),
        ]
    )
