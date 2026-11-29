"""Atributos de textura y morfometría sobre ecualización local CLAHE.

Adaptado y mejorado a partir de la libreta pública de Kaggle de Krishna Yadu:
https://www.kaggle.com/code/krishnayadav456wrsty/soil-grain-v4?scriptVersionId=347775378

Mejoras aplicadas respecto a la libreta original:
1. Recorte rectangular del 15% por lado para eliminar bandeja negra y tira LED.
2. Normalización física real usando ppm_efectivo -> 4.5 px/mm (la libreta original
   usaba el ppm nominal sin ajustar las fotos reducidas de Motorola/Samsung).
3. Exclusión por defecto del brillo promedio crudo (sesgado entre cámaras).
"""

from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern


def _fft_escala_dominante_mm(gray_eq: np.ndarray, ppm: float) -> float:
    """Longitud de onda espacial dominante (en mm) del espectro radial FFT 2D."""
    f = np.fft.fft2(gray_eq.astype(np.float32))
    power = np.abs(np.fft.fftshift(f)) ** 2
    h, w = gray_eq.shape
    cy, cx = h // 2, w // 2
    y, x = np.indices((h, w))
    r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2).astype(int)
    counts = np.maximum(np.bincount(r.ravel()), 1)
    radial_prof = np.bincount(r.ravel(), power.ravel()) / counts
    freqs = np.arange(len(radial_prof))
    valid = freqs > 3
    if not np.any(valid):
        return 0.0
    dom_idx = int(freqs[valid][int(np.argmax(radial_prof[valid]))])
    if dom_idx == 0:
        return 0.0
    wavelength_px = max(h, w) / dom_idx
    return float(wavelength_px / ppm)


def extraer_atributos_clahe_fisicos(
    ruta: Path | str,
    ppm_efectivo: float,
    margen: float = 0.15,
    ppm_objetivo: float = 4.5,
    incluir_brillo_medio: bool = False,
) -> dict[str, float]:
    """Extrae atributos de textura (CLAHE + LBP + GLCM + Canny + Otsu + FFT) en mm."""
    # Cargamos vía PIL para soportar rutas Unicode en Windows sin errores de OpenCV
    with Image.open(ruta) as pil_img:
        rgb = np.asarray(pil_img.convert("RGB"))

    h, w = rgb.shape[:2]
    dx, dy = int(w * margen), int(h * margen)
    rgb = rgb[dy : h - dy, dx : w - dx]

    escala = ppm_objetivo / ppm_efectivo
    nuevo_w = max(8, int(round(rgb.shape[1] * escala)))
    nuevo_h = max(8, int(round(rgb.shape[0] * escala)))
    interp = cv2.INTER_AREA if escala < 1.0 else cv2.INTER_LINEAR
    rgb_res = cv2.resize(rgb, (nuevo_w, nuevo_h), interpolation=interp)
    gray_raw = cv2.cvtColor(rgb_res, cv2.COLOR_RGB2GRAY)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray_eq = clahe.apply(gray_raw)
    ppm = ppm_objetivo

    feats: dict[str, float] = {}

    # 1. Nitidez y gradientes locales (Laplaciano y Sobel sobre gray_eq)
    feats["lap_var"] = float(cv2.Laplacian(gray_eq, cv2.CV_64F).var())

    gx = cv2.Sobel(gray_eq, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_eq, cv2.CV_64F, 0, 1, ksize=3)
    gmag = np.sqrt(gx**2 + gy**2)
    feats["grad_mean"] = float(gmag.mean())
    feats["grad_std"] = float(gmag.std())
    feats["grad_p90"] = float(np.percentile(gmag, 90))

    # 2. Local Binary Patterns (LBP uniforme a radio físico 0.5 mm)
    radius = max(1, int(round(ppm * 0.5)))
    lbp = local_binary_pattern(gray_eq, 8, radius, method="uniform")
    hist, _ = np.histogram(lbp, bins=10, range=(0, 10), density=True)
    for i, val in enumerate(hist):
        feats[f"lbp_{i}"] = float(val)

    # 3. Matriz de co-ocurrencia (GLCM a distancia física 1.0 mm)
    step = max(1, int(round(ppm * 1.0)))
    glcm = graycomatrix(
        gray_eq,
        distances=[step],
        angles=[0, np.pi / 2],
        levels=256,
        symmetric=True,
        normed=True,
    )
    feats["glcm_contrast"] = float(graycoprops(glcm, "contrast").mean())
    feats["glcm_homogeneity"] = float(graycoprops(glcm, "homogeneity").mean())
    feats["glcm_energy"] = float(graycoprops(glcm, "energy").mean())
    feats["glcm_correlation"] = float(graycoprops(glcm, "correlation").mean())

    # 4. Densidad de bordes Canny multiescala en diámetros físicos (mm)
    min_side = min(gray_eq.shape)
    max_k = min_side - 1 if min_side % 2 == 0 else min_side
    for mm_scale in (0.2, 0.63, 2.0, 6.3, 20.0):
        ksize = max(1, int(round(ppm * mm_scale)))
        if ksize % 2 == 0:
            ksize += 1
        ksize = max(1, min(ksize, max_k))
        blurred = cv2.GaussianBlur(gray_eq, (ksize, ksize), 0)
        edges = cv2.Canny(blurred, 50, 150)
        feats[f"edge_density_{mm_scale}mm"] = float(edges.mean() / 255.0)

    # 5. Segmentación de Otsu y diámetros equivalentes de granos (en mm)
    _, thresh = cv2.threshold(gray_eq, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(thresh, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    areas_mm2 = [cv2.contourArea(c) / (ppm**2) for c in contours if cv2.contourArea(c) > 0]
    area_img_mm2 = (gray_eq.shape[0] * gray_eq.shape[1]) / (ppm**2)
    if areas_mm2:
        diam_mm = 2.0 * np.sqrt(np.asarray(areas_mm2, dtype=np.float64) / np.pi)
        feats["blob_diam_mean_mm"] = float(diam_mm.mean())
        feats["blob_diam_median_mm"] = float(np.median(diam_mm))
        feats["blob_diam_p90_mm"] = float(np.percentile(diam_mm, 90))
        feats["blob_count_per_mm2"] = float(len(diam_mm) / area_img_mm2)
    else:
        feats["blob_diam_mean_mm"] = 0.0
        feats["blob_diam_median_mm"] = 0.0
        feats["blob_diam_p90_mm"] = 0.0
        feats["blob_count_per_mm2"] = 0.0

    # 6. Escala dominante FFT en mm
    feats["fft_dominant_scale_mm"] = _fft_escala_dominante_mm(gray_eq, ppm)

    # 7. Contraste crudo (sin brillo medio por defecto para evitar sesgo de cámara)
    raw_f = gray_raw.astype(np.float32) / 255.0
    feats["raw_std"] = float(np.std(raw_f))
    feats["raw_iqr"] = float(np.percentile(raw_f, 75) - np.percentile(raw_f, 25))
    if incluir_brillo_medio:
        feats["raw_mean"] = float(np.mean(raw_f))

    return feats
