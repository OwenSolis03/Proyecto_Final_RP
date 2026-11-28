"""Carga de metadatos, emparejamiento de fotos y preprocesamiento físico."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

from src.config import RAW_DATA_DIR


def detectar_camara(nombre: str) -> str:
    """Identifica el modelo de celular a partir del nombre del archivo."""
    if nombre.startswith("Motorola_Edge_60_fusion"):
        return "Motorola Edge 60 Fusion"
    if nombre.startswith("Motorola_Edge"):
        return "Motorola Edge"
    if nombre.startswith("Samsung_A52"):
        return "Samsung A52"
    if nombre.startswith("iPhone14"):
        return "iPhone 14"
    if nombre.startswith("iPhone16") or nombre.startswith("iPhone_16"):
        return "iPhone 16"
    raise ValueError(f"Cámara no reconocida para el archivo: {nombre}")


def detectar_sample_id(nombre: str, split: str, ids_validos: set[str]) -> str:
    """Empareja el nombre de una foto con su sample_id oficial."""
    if split == "train":
        for sid in ids_validos:
            if f"_{sid}_" in nombre:
                return sid
    else:
        norm = nombre.replace("ü", "ue").replace(",", "_")
        for sid in sorted(ids_validos, key=len, reverse=True):
            if sid in norm:
                return sid
    raise ValueError(f"No se pudo emparejar sample_id para: {nombre}")


def cargar_tabla_fotos(raw_dir: Path = RAW_DATA_DIR) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Devuelve (fotos_df, train_labels, sample_sub) con ppm_efectivo calculado."""
    train_labels = pd.read_csv(raw_dir / "Training_labels_updated.csv")
    sample_sub = pd.read_csv(raw_dir / "sample_submission.csv")
    ppm_df = pd.read_csv(raw_dir / "ppm_updated.csv").set_index("phone")

    train_ids = set(train_labels["sample_id"])
    test_ids = set(sample_sub["sample_id"])

    registros = []
    for split, patron, ids_validos in [
        ("train", "Training-All_Photos_updated/**/*.*", train_ids),
        ("test", "Test_All_Photos/**/*.*", test_ids),
    ]:
        for ruta in sorted(raw_dir.glob(patron)):
            phone = detectar_camara(ruta.name)
            sid = detectar_sample_id(ruta.name, split, ids_validos)
            w, h = Image.open(ruta).size
            nom_w, nom_h, nom_ppm = ppm_df.loc[phone, ["width", "height", "ppm"]]
            factor_escala = max(w, h) / max(nom_w, nom_h)
            ppm_efectivo = float(nom_ppm) * factor_escala
            registros.append(
                {
                    "split": split,
                    "ruta": str(ruta),
                    "archivo": ruta.name,
                    "sample_id": sid,
                    "phone": phone,
                    "w": w,
                    "h": h,
                    "ppm_efectivo": ppm_efectivo,
                }
            )

    fotos_df = pd.DataFrame(registros)
    return fotos_df, train_labels, sample_sub


def preprocesar_imagen_gris(
    ruta: Path | str,
    ppm_efectivo: float,
    margen: float = 0.15,
    ppm_objetivo: float = 4.5,
) -> np.ndarray:
    """Recorta bordes, normaliza escala física (px/mm) y convierte a gris [0, 1]."""
    img = Image.open(ruta).convert("RGB")
    w, h = img.size

    # 1. Recorte rectangular del margen elegido (elimina bandeja y tira LED)
    dx, dy = int(w * margen), int(h * margen)
    img = img.crop((dx, dy, w - dx, h - dy))

    # 2. Normalizar todas las cámaras a la misma escala física (px/mm)
    escala = ppm_objetivo / ppm_efectivo
    nuevo_w = max(8, int(round(img.width * escala)))
    nuevo_h = max(8, int(round(img.height * escala)))
    img = img.resize((nuevo_w, nuevo_h), Image.Resampling.LANCZOS)

    # 3. Escala de grises en [0, 1] (evita el sesgo de color RGB entre cámaras)
    gris = np.asarray(img.convert("L"), dtype=np.float32) / 255.0
    return gris
