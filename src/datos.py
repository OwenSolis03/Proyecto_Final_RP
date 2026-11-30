"""Carga de metadatos, emparejamiento de fotos y preprocesamiento físico.

Las fotos vienen de 5 celulares con resoluciones distintas. Este módulo:

- identifica la cámara y el ``sample_id`` de cada archivo a partir de su nombre,
- calcula la escala efectiva en píxeles por milímetro (``ppm_efectivo``) de cada
  foto, corrigiendo las fotos que se guardaron reducidas respecto a la resolución
  nominal de ``ppm_updated.csv``,
- y entrega una versión en gris de cada foto a una escala física común.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

from src.config import RAW_DATA_DIR


def detectar_camara(nombre: str) -> str:
    """Identifica el modelo de celular a partir del nombre del archivo.

    Parámetros
    ----------
    nombre : str
        Nombre del archivo (sin carpeta), p. ej. ``"Samsung_A52_..."``.

    Devuelve
    --------
    str
        Nombre de la cámara tal como aparece en la columna ``phone`` de
        ``ppm_updated.csv``.

    Lanza
    -----
    ValueError
        Si el prefijo no corresponde a ninguna cámara conocida.
    """
    # El orden importa: "Motorola_Edge_60_fusion" también empieza con "Motorola_Edge".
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
    """Empareja el nombre de una foto con su sample_id oficial.

    En ``train`` el id aparece delimitado por guiones bajos (``_<id>_``). En
    ``test`` los nombres tienen variaciones (``ü`` escrita como ``ue``, comas en
    lugar de guiones bajos), así que se normalizan y se busca el id como subcadena,
    probando primero los ids más largos para no confundir un id con un prefijo de otro.

    Parámetros
    ----------
    nombre : str
        Nombre del archivo de la foto.
    split : str
        ``"train"`` o ``"test"``.
    ids_validos : set[str]
        Ids oficiales del split correspondiente.

    Devuelve
    --------
    str
        El ``sample_id`` emparejado.

    Lanza
    -----
    ValueError
        Si ningún id válido aparece en el nombre.
    """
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
    """Devuelve (fotos_df, train_labels, sample_sub) con ppm_efectivo calculado.

    Recorre todas las fotos de entrenamiento y prueba, y arma una tabla con una
    fila por foto. ``ppm_efectivo`` reescala el ppm nominal de la cámara según la
    resolución real del archivo: ``ppm_nominal * max(w, h) / max(w_nominal, h_nominal)``.

    Parámetros
    ----------
    raw_dir : Path, opcional
        Carpeta con los datos crudos de Kaggle (por defecto ``datos/raw``).

    Devuelve
    --------
    fotos_df : pd.DataFrame
        Columnas ``split, ruta, archivo, sample_id, phone, w, h, ppm_efectivo``.
    train_labels : pd.DataFrame
        Curvas granulométricas reales por ``sample_id`` (``Training_labels_updated.csv``).
    sample_sub : pd.DataFrame
        Plantilla de envío con el orden oficial de los ``sample_id`` de prueba.
    """
    train_labels = pd.read_csv(raw_dir / "Training_labels_updated.csv")
    sample_sub = pd.read_csv(raw_dir / "sample_submission.csv")
    # Resolución nominal (width, height) y píxeles por mm (ppm) de cada cámara.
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
            w, h = Image.open(ruta).size  # solo lee la cabecera, no decodifica la imagen
            nom_w, nom_h, nom_ppm = ppm_df.loc[phone, ["width", "height", "ppm"]]
            # Si la foto se guardó a menor resolución que la nominal, su ppm baja en proporción.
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
    """Recorta bordes, normaliza escala física (px/mm) y convierte a gris [0, 1].

    Es el preprocesamiento común de todos los extractores de atributos, de modo que
    un mismo tamaño de grano en mm ocupe el mismo número de píxeles sin importar
    la cámara.

    Parámetros
    ----------
    ruta : Path | str
        Ruta de la foto.
    ppm_efectivo : float
        Píxeles por mm de la foto original (ver :func:`cargar_tabla_fotos`).
    margen : float, opcional
        Fracción a recortar en cada lado (0.15 = 15 %), para quitar la bandeja
        negra y la tira LED de los bordes.
    ppm_objetivo : float, opcional
        Escala física común a la que se reescalan todas las fotos (px/mm).

    Devuelve
    --------
    np.ndarray
        Imagen ``float32`` 2D en escala de grises con valores en [0, 1].
    """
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
