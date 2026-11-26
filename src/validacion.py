"""Esquemas de validación cruzada sin fuga de información entre muestras o cámaras."""

from __future__ import annotations

from typing import Callable, Tuple
import numpy as np
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut

from src.metrica import asegurar_curva_valida, emd_curvas


def obtener_particionador(grupos: np.ndarray, n_splits: int | None = None):
    """Devuelve LeaveOneGroupOut o GroupKFold según el número de grupos."""
    n_grupos = len(np.unique(grupos))
    if n_splits is None or n_splits >= n_grupos:
        return LeaveOneGroupOut()
    return GroupKFold(n_splits=n_splits)


def evaluar_modelo_cv(
    X: np.ndarray,
    y: np.ndarray,
    grupos: np.ndarray,
    crear_modelo: Callable[[], object],
    n_splits: int | None = None,
) -> Tuple[float, float, np.ndarray]:
    """Evalúa un modelo con validación por grupos y devuelve (media, std, oof_preds)."""
    splitter = obtener_particionador(grupos, n_splits=n_splits)
    oof = np.zeros_like(y, dtype=np.float64)
    scores = []

    for train_idx, val_idx in splitter.split(X, y, grupos):
        modelo = crear_modelo()
        modelo.fit(X[train_idx], y[train_idx])
        preds = asegurar_curva_valida(modelo.predict(X[val_idx]))
        oof[val_idx] = preds
        scores.append(emd_curvas(y[val_idx], preds))

    return float(np.mean(scores)), float(np.std(scores)), oof
