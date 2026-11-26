"""Extracción de atributos clásicos de imagen (color, textura y frecuencias)."""

from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image


def extraer_atributos_imagen(ruta: Path | str, tamano: int = 256) -> dict[str, float]:
    """Extrae un vector interpretable de atributos de color, gradientes y energía espectral."""
    img = Image.open(ruta).convert("RGB").resize((tamano, tamano), Image.Resampling.BILINEAR)
    rgb = np.asarray(img, dtype=np.float32) / 255.0

    feats: dict[str, float] = {}

    # 1. Estadísticas de color RGB
    for idx, canal in enumerate(("r", "g", "b")):
        vals = rgb[:, :, idx]
        feats[f"{canal}_mean"] = float(np.mean(vals))
        feats[f"{canal}_std"] = float(np.std(vals))
        feats[f"{canal}_q25"] = float(np.percentile(vals, 25))
        feats[f"{canal}_q75"] = float(np.percentile(vals, 75))

    # 2. Intensidad en escala de grises y gradientes (rugosidad / bordes de granos)
    gris = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    gx = np.diff(gris, axis=1)
    gy = np.diff(gris, axis=0)
    mag = np.sqrt(gx[:-1, :] ** 2 + gy[:, :-1] ** 2)

    feats["gray_mean"] = float(np.mean(gris))
    feats["gray_std"] = float(np.std(gris))
    feats["grad_mean"] = float(np.mean(mag))
    feats["grad_std"] = float(np.std(mag))
    feats["grad_q90"] = float(np.percentile(mag, 90))

    # 3. Energía en bandas de frecuencia (FFT 2D): granos finos -> frecuencias altas
    fft2 = np.abs(np.fft.fftshift(np.fft.fft2(gris - np.mean(gris)))) ** 2
    yy, xx = np.ogrid[:tamano, :tamano]
    centro = tamano / 2.0
    radio = np.sqrt((yy - centro) ** 2 + (xx - centro) ** 2)
    r_max = centro

    energia_total = float(np.sum(fft2)) + 1e-12
    bandas = [(0.02, 0.10), (0.10, 0.25), (0.25, 0.50), (0.50, 1.00)]
    for i, (r0, r1) in enumerate(bandas):
        mask = (radio >= r0 * r_max) & (radio < r1 * r_max)
        feats[f"fft_band_{i}"] = float(np.sum(fft2[mask]) / energia_total)

    return feats
