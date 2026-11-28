"""Extracción de atributos interpretables de textura en escala de grises."""

from __future__ import annotations

from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter

from src.datos import preprocesar_imagen_gris


def extraer_atributos_textura(
    ruta: Path | str,
    ppm_efectivo: float,
    margen: float = 0.15,
    ppm_objetivo: float = 4.5,
) -> dict[str, float]:
    """Extrae atributos de textura invariantes al color RGB y al brillo promedio.

    Incluye:
    - Contraste global (desviación estándar y rango intercuartílico en escala de grises).
    - Gradientes locales (fuerza de bordes entre granos/piedras).
    - Energía radial en 5 bandas de frecuencia (FFT 2D normalizada).
    """
    gris = preprocesar_imagen_gris(
        ruta=ruta,
        ppm_efectivo=ppm_efectivo,
        margen=margen,
        ppm_objetivo=ppm_objetivo,
    )

    feats: dict[str, float] = {}

    # 1. Contraste (invariante al brillo promedio: no usamos gris.mean())
    feats["contraste_std"] = float(np.std(gris))
    feats["contraste_iqr"] = float(np.percentile(gris, 75) - np.percentile(gris, 25))

    # 2. Gradientes locales (diferencias entre píxeles vecinos -> bordes de granos)
    gx = np.diff(gris, axis=1)
    gy = np.diff(gris, axis=0)
    mag = np.sqrt(gx[:-1, :] ** 2 + gy[:, :-1] ** 2)

    feats["grad_mean"] = float(np.mean(mag))
    feats["grad_std"] = float(np.std(mag))
    feats["grad_q90"] = float(np.percentile(mag, 90))
    feats["grad_q95"] = float(np.percentile(mag, 95))

    # 3. Energía por bandas de frecuencia espacial (FFT 2D normalizada)
    # Usamos un recorte cuadrado centrado solo para que las frecuencias radiales sean isotrópicas
    h, w = gris.shape
    lado = min(h, w)
    y0, x0 = (h - lado) // 2, (w - lado) // 2
    cuadro = gris[y0 : y0 + lado, x0 : x0 + lado]
    cuadro = cuadro - np.mean(cuadro)

    fft2 = np.abs(np.fft.fftshift(np.fft.fft2(cuadro))) ** 2
    yy, xx = np.ogrid[:lado, :lado]
    centro = lado / 2.0
    radio = np.sqrt((yy - centro) ** 2 + (xx - centro) ** 2) / centro

    energia_total = float(np.sum(fft2[radio >= 0.02])) + 1e-12
    bandas = [(0.02, 0.08), (0.08, 0.18), (0.18, 0.35), (0.35, 0.60), (0.60, 1.00)]
    for i, (r0, r1) in enumerate(bandas):
        mask = (radio >= r0) & (radio < r1)
        feats[f"fft_banda_{i}"] = float(np.sum(fft2[mask]) / energia_total)

    return feats


def extraer_atributos_multiescala(
    ruta: Path | str,
    ppm_efectivo: float,
    margen: float = 0.15,
    ppm_objetivo: float = 4.5,
    normalizar_std: bool = False,
) -> dict[str, float]:
    """Extrae atributos de textura multiescala (Diferencia de Gaussianas en mm) + FFT.

    Cada banda DoG mide cuánta energía de textura existe exactamente en una escala
    física de tamaño de grano (desde <0.3 mm hasta 12 mm).
    """
    gris = preprocesar_imagen_gris(
        ruta=ruta,
        ppm_efectivo=ppm_efectivo,
        margen=margen,
        ppm_objetivo=ppm_objetivo,
    )

    feats: dict[str, float] = {}
    if not normalizar_std:
        feats["contraste_std"] = float(np.std(gris))
        feats["contraste_iqr"] = float(np.percentile(gris, 75) - np.percentile(gris, 25))
        base = gris - np.mean(gris)
    else:
        base = (gris - np.mean(gris)) / (np.std(gris) + 1e-6)

    # 1. Pirámide de desenfoques gaussianos a escalas físicas reales (mm -> píxeles)
    sigmas_mm = [0.3, 0.7, 1.5, 3.0, 6.0, 12.0]
    suavizadas = [base] + [gaussian_filter(base, sigma=s * ppm_objetivo) for s in sigmas_mm]

    energias_dog = []
    for i in range(len(suavizadas) - 1):
        dog = suavizadas[i] - suavizadas[i + 1]
        std_dog = float(np.std(dog))
        energias_dog.append(std_dog ** 2)
        feats[f"dog_{i}_std"] = std_dog
        feats[f"dog_{i}_q90"] = float(np.percentile(np.abs(dog), 90))

    # Proporción relativa de energía por escala (100% invariante al contraste global de la cámara)
    suma_e = sum(energias_dog) + 1e-12
    for i, e in enumerate(energias_dog):
        feats[f"dog_{i}_rel"] = float(e / suma_e)

    # 2. Energía por bandas radiales de frecuencia (FFT 2D normalizada)
    h, w = base.shape
    lado = min(h, w)
    y0, x0 = (h - lado) // 2, (w - lado) // 2
    cuadro = base[y0 : y0 + lado, x0 : x0 + lado]
    cuadro = cuadro - np.mean(cuadro)

    fft2 = np.abs(np.fft.fftshift(np.fft.fft2(cuadro))) ** 2
    yy, xx = np.ogrid[:lado, :lado]
    centro = lado / 2.0
    radio = np.sqrt((yy - centro) ** 2 + (xx - centro) ** 2) / centro

    energia_total = float(np.sum(fft2[radio >= 0.02])) + 1e-12
    bandas = [(0.02, 0.08), (0.08, 0.18), (0.18, 0.35), (0.35, 0.60), (0.60, 1.00)]
    for i, (r0, r1) in enumerate(bandas):
        mask = (radio >= r0) & (radio < r1)
        feats[f"fft_banda_{i}"] = float(np.sum(fft2[mask]) / energia_total)

    return feats
