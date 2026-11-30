"""Métrica de evaluación (Distancia de Wasserstein / EMD) y posprocesamiento.

Contiene la implementación local de la métrica oficial de la competencia y dos
formas de forzar una predicción a ser una curva granulométrica válida: corrigiendo
de finos a gruesos (:func:`asegurar_curva_valida`) o de gruesos a finos
(:func:`asegurar_curva_valida_rtl`, usada en el modelo final).
"""

from __future__ import annotations

import numpy as np
from src.config import SIEVE_DIAMETERS_MM


def asegurar_curva_valida(y_pred: np.ndarray) -> np.ndarray:
    """Garantiza las restricciones de la competencia para curvas acumuladas.

    1. Valores dentro del rango [0, 100].
    2. Secuencia monótona no decreciente por fila.
    3. Último valor (200 mm) igual a 100.0.

    Parámetros
    ----------
    y_pred : np.ndarray
        Predicciones de forma ``(n_muestras, 11)`` o una sola curva ``(11,)``,
        en porcentaje acumulado que pasa.

    Devuelve
    --------
    np.ndarray
        Copia corregida de forma ``(n_muestras, 11)`` (siempre 2D, aunque la
        entrada sea 1D). La entrada no se modifica.
    """
    arr = np.asarray(y_pred, dtype=np.float64).copy()
    if arr.ndim == 1:
        arr = arr[None, :]  # una sola curva -> matriz de 1 fila
    arr = np.clip(arr, 0.0, 100.0)
    # Máximo acumulado: cada tamiz vale al menos lo mismo que el anterior (monotonía).
    arr = np.maximum.accumulate(arr, axis=1)
    arr[:, -1] = 100.0  # por definición todo el material pasa el tamiz de 200 mm
    return arr


def asegurar_curva_valida_rtl(y_pred: np.ndarray) -> np.ndarray:
    """Garantiza restricciones aplicando monotonía de derecha a izquierda (200 mm -> 0.002 mm).

    En suelos muy gruesos, los tamices sub-píxel pueden sobreestimar un poco por
    ruido y arrastrar hacia arriba a los tamices visibles con ``maximum.accumulate``.
    Recorrer con ``minimum.accumulate`` desde los tamices visibles (``200 mm``) hacia
    los finos acota el ruido sub-píxel sin alterar la monotonía ni el extremo ``100.0``.

    Ejemplo: ``[10, 40, 30, 100]`` queda ``[10, 40, 40, 100]`` con
    :func:`asegurar_curva_valida` (sube el tamiz grueso) y ``[10, 30, 30, 100]``
    con esta función (baja el tamiz fino).

    Parámetros
    ----------
    y_pred : np.ndarray
        Predicciones ``(n_muestras, 11)`` o una sola curva ``(11,)``, en %.

    Devuelve
    --------
    np.ndarray
        Copia corregida, siempre 2D ``(n_muestras, 11)``.
    """
    arr = np.atleast_2d(np.asarray(y_pred, dtype=np.float64)).copy()
    arr = np.clip(arr, 0.0, 100.0)
    arr[:, -1] = 100.0
    # Mínimo acumulado recorriendo de 200 mm hacia 0.002 mm: cada tamiz queda
    # como máximo igual al siguiente más grueso.
    arr = np.minimum.accumulate(arr[:, ::-1], axis=1)[:, ::-1]
    # El resultado ya es monótono; se pasa por la versión LTR solo como salvaguarda.
    return asegurar_curva_valida(arr)


def emd_curvas(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    diametros_mm: np.ndarray = SIEVE_DIAMETERS_MM,
) -> float:
    """Calcula la EMD oficial de Kaggle (Wasserstein-1 ponderada en escala log10).

    Fórmula oficial por muestra:
        EMD = sum_{i=1}^{10} |F_i - F_hat_i| * (log10(x_{i+1}) - log10(x_i))
    donde F_i y F_hat_i están en porcentaje [0, 100].

    Parámetros
    ----------
    y_true : np.ndarray
        Curvas reales ``(n_muestras, 11)`` o ``(11,)``.
    y_pred : np.ndarray
        Curvas predichas, misma forma; se corrigen antes con
        :func:`asegurar_curva_valida`, igual que haría un envío válido.
    diametros_mm : np.ndarray, opcional
        Diámetros de los tamices en mm (por defecto los 11 oficiales).

    Devuelve
    --------
    float
        EMD promedio sobre las muestras (menor es mejor).
    """
    yt = np.asarray(y_true, dtype=np.float64)
    yp = asegurar_curva_valida(y_pred)
    if yt.ndim == 1:
        yt = yt[None, :]

    pesos_log = np.diff(np.log10(diametros_mm))  # 10 intervalos: log10(x_{i+1}) - log10(x_i)
    error_abs = np.abs(yt[:, :-1] - yp[:, :-1])  # primeros 10 puntos (i = 1..10)
    emd_por_muestra = np.sum(error_abs * pesos_log[None, :], axis=1)
    return float(np.mean(emd_por_muestra))
