"""Validación cruzada por muestra (sin fuga de fotos) y bitácora de experimentos."""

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
    """
    logo = LeaveOneGroupOut()
    pred_muestras = []
    scores_por_muestra = []

    for train_idx, val_idx in logo.split(X, y, sample_ids):
        sid = sample_ids[val_idx[0]]
        modelo = crear_modelo()
        modelo.fit(X[train_idx], y[train_idx])

        preds_fotos = modelo.predict(X[val_idx])
        pred_muestra = asegurar_curva_valida(np.mean(preds_fotos, axis=0))[0]
        y_real_muestra = y[val_idx[0]]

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
    """Agrega o actualiza una fila por exp_id en experimentos.csv."""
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

    df = df[df["id"] != exp_id]
    df = pd.concat([df, pd.DataFrame([nueva_fila])], ignore_index=True)
    df.to_csv(ruta_csv, index=False)
    return df
