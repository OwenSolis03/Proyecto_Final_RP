"""Validación cruzada por muestra (sin fuga de fotos) y bitácora de experimentos.

Cada muestra de suelo tiene varias fotos con la misma curva objetivo. Si fotos de
una misma muestra quedaran en entrenamiento y validación a la vez, el modelo podría
memorizar la muestra y la CV saldría optimista. Por eso los folds agrupan por
``sample_id``, y la predicción de una muestra es el promedio de las de sus fotos,
igual que en el envío.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Callable
import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneGroupOut

from src.config import EXPERIMENTS_CSV, TARGET_COLS
from src.metrica import asegurar_curva_valida, emd_curvas


def evaluar_loocv_por_muestra(
    X: np.ndarray,
    y: np.ndarray,
    sample_ids: np.ndarray,
    crear_modelo: Callable[[], object],
) -> tuple[float, float, pd.DataFrame, pd.DataFrame]:
    """Evalúa con Leave-One-Sample-Out (24 folds), promediando fotos por muestra.

    En cada fold:
    1. Entrena con todas las fotos de las 23 muestras restantes.
    2. Predice todas las fotos de la muestra que quedó fuera.
    3. Promedia las predicciones de esas fotos para obtener 1 curva por muestra.
    4. Calcula la EMD oficial de esa muestra.

    Parámetros
    ----------
    X : np.ndarray
        Atributos, una fila por foto ``(n_fotos, n_atributos)``.
    y : np.ndarray
        Curvas objetivo por foto ``(n_fotos, 11)`` (todas las fotos de una muestra
        comparten la misma curva).
    sample_ids : np.ndarray
        ``sample_id`` de cada foto ``(n_fotos,)``; define los grupos.
    crear_modelo : Callable[[], object]
        Fábrica sin argumentos que devuelve un modelo nuevo sin entrenar en cada fold.

    Devuelve
    --------
    emd_media : float
        EMD promedio sobre las muestras.
    emd_std : float
        Desviación estándar de la EMD entre muestras.
    oof_df : pd.DataFrame
        Predicción fuera de fold por muestra: ``sample_id`` + las 11 columnas objetivo.
    scores_df : pd.DataFrame
        ``sample_id``, ``emd`` y ``n_fotos`` por muestra, de peor a mejor EMD.
    """
    logo = LeaveOneGroupOut()
    pred_muestras = []
    scores_por_muestra = []

    for train_idx, val_idx in logo.split(X, y, sample_ids):
        sid = sample_ids[val_idx[0]]
        modelo = crear_modelo()
        modelo.fit(X[train_idx], y[train_idx])

        preds_fotos = modelo.predict(X[val_idx])
        # Una curva por muestra: promedio de sus fotos, corregido a curva válida
        pred_muestra = asegurar_curva_valida(np.mean(preds_fotos, axis=0))[0]
        y_real_muestra = y[val_idx[0]]  # todas las fotos del grupo tienen la misma etiqueta

        score = emd_curvas(y_real_muestra, pred_muestra)
        scores_por_muestra.append({"sample_id": sid, "emd": score, "n_fotos": len(val_idx)})
        pred_muestras.append({"sample_id": sid, **dict(zip(TARGET_COLS, pred_muestra))})

    scores_df = pd.DataFrame(scores_por_muestra).sort_values("emd", ascending=False).reset_index(drop=True)
    oof_df = pd.DataFrame(pred_muestras)
    return float(scores_df["emd"].mean()), float(scores_df["emd"].std()), oof_df, scores_df


def evaluar_cross_camera_cv(
    X: np.ndarray,
    y: np.ndarray,
    sample_ids: np.ndarray,
    phones: np.ndarray,
    crear_modelo: Callable[[], object],
) -> tuple[float, float, dict[str, float]]:
    """Evalúa generalización a muestra NO vista Y cámara NO vista (Motorola <-> Samsung).

    Para cada muestra 's' fotografiada con la cámara destino, entrena solo con fotos
    de la otra cámara excluyendo cualquier foto de la misma muestra 's' (cero fugas).

    Parámetros
    ----------
    X, y, sample_ids, crear_modelo
        Igual que en :func:`evaluar_loocv_por_muestra`.
    phones : np.ndarray
        Nombre de la cámara de cada foto ``(n_fotos,)``, como lo devuelve
        :func:`src.datos.detectar_camara`.

    Devuelve
    --------
    emd_media : float
        EMD promedio sobre todas las muestras evaluadas en ambas direcciones.
    emd_std : float
        Desviación estándar de esas EMD.
    por_direccion : dict[str, float]
        EMD promedio de cada dirección, p. ej. ``"Motorola Edge -> Samsung A52"``.
    """
    pares = [
        ("Motorola Edge", "Samsung A52"),
        ("Samsung A52", "Motorola Edge"),
    ]
    todos_scores = []
    por_direccion: dict[str, float] = {}

    for cam_train, cam_val in pares:
        mask_val_cam = phones == cam_val
        muestras_val = np.unique(sample_ids[mask_val_cam])
        scores_dir = []

        for sid in muestras_val:
            train_idx = np.where((phones == cam_train) & (sample_ids != sid))[0]
            val_idx = np.where((phones == cam_val) & (sample_ids == sid))[0]

            modelo = crear_modelo()
            modelo.fit(X[train_idx], y[train_idx])

            preds_fotos = modelo.predict(X[val_idx])
            pred_muestra = asegurar_curva_valida(np.mean(preds_fotos, axis=0))[0]
            y_real = y[val_idx[0]]

            score = emd_curvas(y_real, pred_muestra)
            scores_dir.append(score)
            todos_scores.append(score)

        por_direccion[f"{cam_train} -> {cam_val}"] = float(np.mean(scores_dir))

    return float(np.mean(todos_scores)), float(np.std(todos_scores)), por_direccion


def _es_vacio(valor: object) -> bool:
    """Indica si un puntaje falta: ``None``, ``NaN`` (celda vacía leída del CSV) o texto vacío."""
    if valor is None:
        return True
    if isinstance(valor, str):
        return valor.strip() == ""
    return bool(pd.isna(valor))


def registrar_experimento(
    exp_id: str,
    nombre: str,
    modelo: str,
    atributos: str,
    validacion: str,
    cv_emd: float,
    cv_std: float,
    lb_publico: str | float = "",
    lb_privado: str | float = "",
    notas: str = "",
    ruta_csv: Path = EXPERIMENTS_CSV,
) -> pd.DataFrame:
    """Agrega o actualiza una fila por exp_id en experimentos.csv.

    Si ya existe una fila con el mismo ``exp_id`` se reemplaza (se mueve al final);
    si no, se agrega. La fecha se llena con el día de hoy y las métricas de CV se
    redondean a 4 decimales.

    Los puntajes de leaderboard se conservan: si ``lb_publico`` o ``lb_privado``
    llegan vacíos (``""`` o ``None``) y la fila anterior ya tenía un valor, se
    mantiene el anterior. Así, volver a ejecutar una libreta no borra los puntajes
    oficiales anotados después del envío. Para cambiar un puntaje, pasa el nuevo valor.

    Parámetros
    ----------
    exp_id : str
        Identificador único del experimento (clave de la fila).
    nombre : str
        Nombre corto y legible.
    modelo : str
        Descripción del modelo e hiperparámetros.
    atributos : str
        Descripción del conjunto de atributos usado.
    validacion : str
        Esquema de validación (p. ej. ``"LOSO 24 folds"``).
    cv_emd : float
        EMD media de la validación cruzada.
    cv_std : float
        Desviación estándar de la EMD de validación cruzada.
    lb_publico : str | float, opcional
        Puntaje del leaderboard público, si ya se envió. Vacío conserva el anterior.
    lb_privado : str | float, opcional
        Puntaje del leaderboard privado, si ya se conoce. Vacío conserva el anterior.
    notas : str, opcional
        Observaciones libres.
    ruta_csv : Path, opcional
        Archivo de la bitácora (por defecto ``experimentos.csv`` en la raíz).

    Devuelve
    --------
    pd.DataFrame
        La bitácora completa tras guardar.
    """
    cols = [
        "id",
        "fecha",
        "nombre",
        "modelo",
        "atributos",
        "validacion",
        "cv_emd",
        "cv_std",
        "lb_publico",
        "lb_privado",
        "notas",
    ]
    if ruta_csv.exists():
        df = pd.read_csv(ruta_csv)
    else:
        df = pd.DataFrame(columns=cols)

    # Conserva los puntajes de leaderboard ya registrados si no se pasa uno nuevo
    previa = df[df["id"] == exp_id]
    if not previa.empty:
        if _es_vacio(lb_publico) and not _es_vacio(previa["lb_publico"].iloc[-1]):
            lb_publico = previa["lb_publico"].iloc[-1]
        if _es_vacio(lb_privado) and not _es_vacio(previa["lb_privado"].iloc[-1]):
            lb_privado = previa["lb_privado"].iloc[-1]

    nueva_fila = {
        "id": exp_id,
        "fecha": str(date.today()),
        "nombre": nombre,
        "modelo": modelo,
        "atributos": atributos,
        "validacion": validacion,
        "cv_emd": round(cv_emd, 4),
        "cv_std": round(cv_std, 4),
        "lb_publico": lb_publico,
        "lb_privado": lb_privado,
        "notas": notas,
    }

    df = df[df["id"] != exp_id]  # elimina la versión anterior del mismo experimento
    df = pd.concat([df, pd.DataFrame([nueva_fila])], ignore_index=True)
    df.to_csv(ruta_csv, index=False)
    return df
