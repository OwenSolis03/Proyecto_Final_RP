"""Extracción de atributos interpretables de textura en escala de grises.

Todas las funciones parten de :func:`src.datos.preprocesar_imagen_gris`, así que
trabajan sobre fotos recortadas y reescaladas a ``ppm_objetivo`` px/mm. Con esa
escala común, un filtro de ``sigma = s * ppm_objetivo`` píxeles corresponde a
``s`` milímetros reales, y los atributos se pueden leer en términos de tamaño de grano.

Ninguno usa el brillo promedio ni el color, porque ambos cambian mucho entre cámaras.
"""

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

    Parámetros
    ----------
    ruta : Path | str
        Ruta de la foto.
    ppm_efectivo : float
        Píxeles por mm de la foto original.
    margen : float, opcional
        Fracción recortada por lado antes de extraer atributos.
    ppm_objetivo : float, opcional
        Escala física común (px/mm) a la que se reescala la foto.

    Devuelve
    --------
    dict[str, float]
        13 atributos: ``contraste_std``, ``contraste_iqr``, ``grad_mean``,
        ``grad_std``, ``grad_q90``, ``grad_q95`` y ``fft_banda_0`` a ``fft_banda_4``.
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
    # Se recortan a la misma forma (h-1, w-1) para combinarlas en la magnitud del gradiente.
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
    cuadro = cuadro - np.mean(cuadro)  # quita la componente DC (brillo medio)

    # Espectro de potencia centrado (frecuencia cero en el centro de la matriz)
    fft2 = np.abs(np.fft.fftshift(np.fft.fft2(cuadro))) ** 2
    yy, xx = np.ogrid[:lado, :lado]
    centro = lado / 2.0
    # Radio normalizado: 0 = frecuencia cero, 1 = frecuencia de Nyquist en los ejes
    radio = np.sqrt((yy - centro) ** 2 + (xx - centro) ** 2) / centro

    # Energía total excluyendo las frecuencias muy bajas (iluminación no uniforme)
    energia_total = float(np.sum(fft2[radio >= 0.02])) + 1e-12
    # Bandas de baja (granos grandes) a alta frecuencia (granos finos / ruido)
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

    Parámetros
    ----------
    ruta : Path | str
        Ruta de la foto.
    ppm_efectivo : float
        Píxeles por mm de la foto original.
    margen : float, opcional
        Fracción recortada por lado.
    ppm_objetivo : float, opcional
        Escala física común (px/mm); convierte los sigmas en mm a píxeles.
    normalizar_std : bool, opcional
        Si es ``True``, la imagen se estandariza (media 0, desviación 1) antes de
        filtrar y no se devuelven ``contraste_std`` ni ``contraste_iqr``. Así los
        atributos quedan invariantes al contraste global de la cámara.

    Devuelve
    --------
    dict[str, float]
        Para cada una de las 6 bandas DoG ``i``: ``dog_{i}_std``, ``dog_{i}_q90``
        y ``dog_{i}_rel`` (fracción de la energía DoG total); además
        ``fft_banda_0`` a ``fft_banda_4`` y, si ``normalizar_std`` es ``False``,
        ``contraste_std`` y ``contraste_iqr`` (25 o 23 atributos en total).

        Banda ``i`` = diferencia entre los suavizados ``i`` e ``i+1`` de la lista
        ``[sin filtrar, 0.3, 0.7, 1.5, 3, 6, 12]`` mm.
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
        # Pasa-banda: conserva solo los detalles entre dos escalas consecutivas
        dog = suavizadas[i] - suavizadas[i + 1]
        std_dog = float(np.std(dog))
        energias_dog.append(std_dog ** 2)
        feats[f"dog_{i}_std"] = std_dog
        feats[f"dog_{i}_q90"] = float(np.percentile(np.abs(dog), 90))

    # Proporción relativa de energía por escala (100% invariante al contraste global de la cámara)
    suma_e = sum(energias_dog) + 1e-12
    for i, e in enumerate(energias_dog):
        feats[f"dog_{i}_rel"] = float(e / suma_e)

    # 2. Energía por bandas radiales de frecuencia (FFT 2D normalizada),
    #    mismo cálculo que en extraer_atributos_textura pero sobre `base`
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


def extraer_set_b_dog18(
    ruta: Path | str,
    ppm_efectivo: float,
    margen: float = 0.15,
    ppm_objetivo: float = 4.5,
) -> dict[str, float]:
    """Devuelve los 18 atributos DoG + FFT filtrando bandas de ruido fino (<0.7 mm).

    Es el "Set B" usado en el envío final. Parte de
    :func:`extraer_atributos_multiescala` (sin normalizar) y descarta las bandas
    DoG 0 y 1 (por debajo de 0.7 mm) y la banda FFT más alta, porque en esas escalas
    domina el ruido del sensor y de la compresión JPEG, no la textura del suelo.

    Parámetros
    ----------
    ruta, ppm_efectivo, margen, ppm_objetivo
        Igual que en :func:`extraer_atributos_multiescala`.

    Devuelve
    --------
    dict[str, float]
        18 atributos: ``contraste_std``, ``contraste_iqr``, ``dog_{2..5}_{std,q90,rel}``
        y ``fft_banda_0`` a ``fft_banda_3``.
    """
    feats = extraer_atributos_multiescala(
        ruta=ruta,
        ppm_efectivo=ppm_efectivo,
        margen=margen,
        ppm_objetivo=ppm_objetivo,
        normalizar_std=False,
    )
    return {
        k: v
        for k, v in feats.items()
        if not (k.startswith("dog_0_") or k.startswith("dog_1_") or k == "fft_banda_4")
    }


def extraer_clean_dog_y_variograma(
    ruta: Path | str,
    ppm_efectivo: float,
    margen: float = 0.15,
    ppm_objetivo: float = 4.5,
) -> tuple[dict[str, float], dict[str, float]]:
    """Extrae 33 atributos Clean DoG (0.7–24 mm sin ruido JPEG) y 7 de semivariograma.

    **Clean DoG.** Pirámide gaussiana que empieza en 0.7 mm (descarta el ruido fino).
    Desde 3 mm la imagen se submuestrea a la mitad para acelerar los filtros grandes;
    como los suavizados gaussianos se componen en cuadratura, el sigma adicional para
    llegar a ``S`` mm desde 3 mm es ``sqrt(S**2 - 3**2)``. Por cada una de las 5 bandas
    se calcula desviación estándar y percentiles 90/98 de ``|DoG|``, su fracción de
    energía y de percentil 98 relativas, y la razón de desviación entre bandas vecinas.

    **Semivariograma.** Para cada distancia ``lag`` en mm, semivarianza media
    horizontal y vertical de la imagen suavizada a 0.7 mm, dividida entre su varianza.
    Cerca de 0 significa píxeles muy parecidos a esa distancia (granos más grandes que
    el lag); cerca de 1, sin correlación. Si el lag no cabe en la imagen se devuelve 1.0.

    Parámetros
    ----------
    ruta : Path | str
        Ruta de la foto.
    ppm_efectivo : float
        Píxeles por mm de la foto original.
    margen : float, opcional
        Fracción recortada por lado.
    ppm_objetivo : float, opcional
        Escala física común (px/mm).

    Devuelve
    --------
    dog_feats : dict[str, float]
        33 atributos: ``contraste_std``, ``contraste_iqr``, ``macro_gt24_std``,
        ``macro_gt24_rel_e``; para cada banda ``07_15``, ``15_30``, ``30_60``,
        ``60_12`` y ``12_24``: ``_std``, ``_q90``, ``_q98``, ``_rel_e`` y ``_rel_q98``;
        y ``ratio_std_0`` a ``ratio_std_3``.
    vario_feats : dict[str, float]
        7 atributos ``vario_{lag}mm`` para lags de 0.7, 1.5, 3, 6, 12, 24 y 48 mm.
    """
    g = preprocesar_imagen_gris(
        ruta=ruta,
        ppm_efectivo=ppm_efectivo,
        margen=margen,
        ppm_objetivo=ppm_objetivo,
    )
    base = g - np.mean(g)

    # Suavizados a resolución completa (sigma en mm -> píxeles)
    b07 = gaussian_filter(base, sigma=0.7 * ppm_objetivo)
    b15 = gaussian_filter(base, sigma=1.5 * ppm_objetivo)
    b30 = gaussian_filter(base, sigma=3.0 * ppm_objetivo)

    # Submuestreo x2 de la versión a 3 mm (ya no tiene detalle fino que perder);
    # a partir de aquí la escala es la mitad de px/mm.
    sub = b30[::2, ::2]
    ppm_sub = ppm_objetivo / 2.0
    # Sigma incremental sobre `sub` para alcanzar 6, 12 y 24 mm en total
    b60_s = gaussian_filter(sub, sigma=np.sqrt(max(0.1, 6.0**2 - 3.0**2)) * ppm_sub)
    b12_s = gaussian_filter(sub, sigma=np.sqrt(max(0.1, 12.0**2 - 3.0**2)) * ppm_sub)
    b24_s = gaussian_filter(sub, sigma=np.sqrt(max(0.1, 24.0**2 - 3.0**2)) * ppm_sub)

    # Bandas DoG nombradas por sus límites en mm ("60_12" = 6 a 12 mm)
    bandas = [
        ("07_15", b07 - b15),
        ("15_30", b15 - b30),
        ("30_60", sub - b60_s),
        ("60_12", b60_s - b12_s),
        ("12_24", b12_s - b24_s),
    ]

    dog_feats: dict[str, float] = {
        "contraste_std": float(np.std(base)),
        "contraste_iqr": float(np.percentile(base, 75) - np.percentile(base, 25)),
        # Residuo de baja frecuencia: estructura mayor a 24 mm (piedras grandes, sombras)
        "macro_gt24_std": float(np.std(b24_s)),
    }
    stds: list[float] = []
    q98s: list[float] = []
    for nom, d in bandas:
        ad = np.abs(d)
        s_v = float(np.std(d))
        q90_v = float(np.percentile(ad, 90))
        q98_v = float(np.percentile(ad, 98))
        dog_feats[f"dog_{nom}_std"] = s_v
        dog_feats[f"dog_{nom}_q90"] = q90_v
        dog_feats[f"dog_{nom}_q98"] = q98_v
        stds.append(s_v)
        q98s.append(q98_v)

    # Proporciones relativas entre bandas (invariantes al contraste global de la cámara)
    sum_e = sum(s**2 for s in stds) + float(np.var(b24_s)) + 1e-12
    sum_q = sum(q98s) + 1e-12
    for (nom, _), s_v, q_v in zip(bandas, stds, q98s):
        dog_feats[f"dog_{nom}_rel_e"] = float((s_v**2) / sum_e)
        dog_feats[f"dog_{nom}_rel_q98"] = float(q_v / sum_q)
    dog_feats["macro_gt24_rel_e"] = float(np.var(b24_s) / sum_e)

    # Pendiente del espectro: cuánto crece/decrece la energía de una banda a la siguiente
    for i in range(len(stds) - 1):
        dog_feats[f"ratio_std_{i}"] = float(stds[i + 1] / (stds[i] + 1e-8))

    # Semivariograma normalizado sobre la imagen suavizada a 0.7 mm
    var_b07 = float(np.var(b07)) + 1e-8
    vario_feats: dict[str, float] = {}
    for lag in [0.7, 1.5, 3.0, 6.0, 12.0, 24.0, 48.0]:
        d_px = max(1, int(round(lag * ppm_objetivo)))
        if d_px < min(b07.shape) // 2:
            # gamma(h) = 0.5 * E[(z(x+h) - z(x))^2], promediando dirección x e y
            vx = np.mean((b07[:, d_px:] - b07[:, :-d_px]) ** 2)
            vy = np.mean((b07[d_px:, :] - b07[:-d_px, :]) ** 2)
            vario_feats[f"vario_{lag}mm"] = float(0.25 * (vx + vy) / var_b07)
        else:
            vario_feats[f"vario_{lag}mm"] = 1.0

    return dog_feats, vario_feats
