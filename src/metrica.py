"""Métrica de evaluación (Distancia de Wasserstein / EMD) y posprocesamiento."""

from __future__ import annotations

import numpy as np
from src.config import SIEVE_DIAMETERS_MM


def asegurar_curva_valida(y_pred: np.ndarray) -> np.ndarray:
    """Garantiza las restricciones de la competencia para curvas acumuladas.

    1. Valores dentro del rango [0, 100].
    2. Secuencia monótona no decreciente por fila.
    3. Último valor (200 mm) igual a 100.0.
    """
    arr = np.asarray(y_pred, dtype=np.float64).copy()
    if arr.ndim == 1:
        arr = arr[None, :]
    arr = np.clip(arr, 0.0, 100.0)
    arr = np.maximum.accumulate(arr, axis=1)
    arr[:, -1] = 100.0
    return arr


def emd_curvas(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    diametros_mm: np.ndarray = SIEVE_DIAMETERS_MM,
) -> float:
    """Calcula la EMD oficial de Kaggle (Wasserstein-1 ponderada en escala log10).

    Fórmula oficial por muestra:
        EMD = sum_{i=1}^{10} |F_i - F_hat_i| * (log10(x_{i+1}) - log10(x_i))
    donde F_i y F_hat_i están en porcentaje [0, 100].
    """
    yt = np.asarray(y_true, dtype=np.float64)
    yp = asegurar_curva_valida(y_pred)
    if yt.ndim == 1:
        yt = yt[None, :]

    pesos_log = np.diff(np.log10(diametros_mm))  # 10 intervalos: log10(x_{i+1}) - log10(x_i)
    error_abs = np.abs(yt[:, :-1] - yp[:, :-1])  # primeros 10 puntos (i = 1..10)
    emd_por_muestra = np.sum(error_abs * pesos_log[None, :], axis=1)
    return float(np.mean(emd_por_muestra))
