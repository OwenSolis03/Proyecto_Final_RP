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
    escala_log: bool = True,
) -> float:
    """Calcula la distancia de Wasserstein-1 (EMD) promedio entre curvas acumuladas.

    Para dos distribuciones acumuladas F y G en [0, 1], W1(F, G) = integral |F(x) - G(x)| dx.
    Por defecto integra en escala log10 de los diámetros (estándar en granulometría).
    """
    yt = np.asarray(y_true, dtype=np.float64) / 100.0
    yp = asegurar_curva_valida(y_pred) / 100.0

    x = np.log10(diametros_mm) if escala_log else diametros_mm
    dx = np.diff(x)

    # Regla del trapecio sobre |F(x) - G(x)| entre puntos de soporte consecutivos
    diff = np.abs(yt - yp)
    area_por_muestra = np.sum(0.5 * (diff[:, :-1] + diff[:, 1:]) * dx[None, :], axis=1)
    return float(np.mean(area_por_muestra))
