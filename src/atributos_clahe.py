"""Atributos de textura y morfometría sobre ecualización local CLAHE.

Adaptado y mejorado a partir de la libreta pública de Kaggle de Krishna Yadu:
https://www.kaggle.com/code/krishnayadav456wrsty/soil-grain-v4?scriptVersionId=347775378

Mejoras aplicadas respecto a la libreta original:
1. Recorte rectangular del 15% por lado para eliminar bandeja negra y tira LED.
2. Normalización física real usando ppm_efectivo -> 4.5 px/mm (la libreta original
   usaba el ppm nominal sin ajustar las fotos reducidas de Motorola/Samsung).
3. Exclusión por defecto del brillo promedio crudo (sesgado entre cámaras).

Funciones públicas:

- :func:`extraer_atributos_clahe_fisicos`: 30 atributos, primera versión adaptada.
- :func:`extraer_atributos_clahe_limpios`: 46 atributos ("CleanCLAHE"), con
  suavizado previo y mosaico CLAHE en mm para reducir la diferencia entre cámaras.
  Es la que usa el modelo final.
"""

from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern


def _fft_escala_dominante_mm(gray_eq: np.ndarray, ppm: float) -> float:
    """Longitud de onda espacial dominante (en mm) del espectro radial FFT 2D.

    Promedia la potencia espectral en anillos de radio entero alrededor de la
    frecuencia cero (perfil radial), toma el radio con más potencia ignorando los
    radios 0 a 3 (iluminación y gradientes globales) y lo convierte a longitud de onda.

    Parámetros
    ----------
    gray_eq : np.ndarray
        Imagen 2D en gris (ecualizada con CLAHE).
    ppm : float
        Píxeles por mm de ``gray_eq``.

    Devuelve
    --------
    float
        Longitud de onda dominante en mm, o 0.0 si la imagen es demasiado pequeña.
    """
    f = np.fft.fft2(gray_eq.astype(np.float32))
    power = np.abs(np.fft.fftshift(f)) ** 2
    h, w = gray_eq.shape
    cy, cx = h // 2, w // 2
    y, x = np.indices((h, w))
    # Radio entero de cada coeficiente respecto al centro del espectro
    r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2).astype(int)
    counts = np.maximum(np.bincount(r.ravel()), 1)  # evita dividir entre cero
    radial_prof = np.bincount(r.ravel(), power.ravel()) / counts  # potencia media por anillo
    freqs = np.arange(len(radial_prof))
    valid = freqs > 3
    if not np.any(valid):
        return 0.0
    dom_idx = int(freqs[valid][int(np.argmax(radial_prof[valid]))])
    if dom_idx == 0:
        return 0.0
    # Aproximación: radio k equivale a k ciclos a lo largo del lado mayor de la imagen
    wavelength_px = max(h, w) / dom_idx
    return float(wavelength_px / ppm)


def extraer_atributos_clahe_fisicos(
    ruta: Path | str,
    ppm_efectivo: float,
    margen: float = 0.15,
    ppm_objetivo: float = 4.5,
    incluir_brillo_medio: bool = False,
) -> dict[str, float]:
    """Extrae atributos de textura (CLAHE + LBP + GLCM + Canny + Otsu + FFT) en mm.

    La foto se recorta, se reescala a ``ppm_objetivo`` px/mm, se pasa a gris y se
    ecualiza con CLAHE (contraste local adaptativo). Todos los radios, distancias y
    tamaños de kernel se definen en milímetros y se convierten a píxeles con
    ``ppm_objetivo``, para que signifiquen lo mismo en todas las cámaras.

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
    incluir_brillo_medio : bool, opcional
        Si es ``True``, agrega ``raw_mean`` (brillo medio crudo). Está apagado por
        defecto porque el brillo depende de la cámara más que del suelo.

    Devuelve
    --------
    dict[str, float]
        30 atributos (31 con ``raw_mean``):

        - ``lap_var``: varianza del Laplaciano (nitidez).
        - ``grad_mean``, ``grad_std``, ``grad_p90``: magnitud del gradiente Sobel.
        - ``lbp_0`` a ``lbp_9``: histograma de patrones binarios locales uniformes.
        - ``glcm_contrast``, ``glcm_homogeneity``, ``glcm_energy``, ``glcm_correlation``.
        - ``edge_density_{0.2,0.63,2.0,6.3,20.0}mm``: fracción de píxeles de borde
          Canny tras suavizar a la escala de cada tamiz.
        - ``blob_diam_mean_mm``, ``blob_diam_median_mm``, ``blob_diam_p90_mm``,
          ``blob_count_per_mm2``: diámetros equivalentes de las regiones Otsu.
        - ``fft_dominant_scale_mm``: longitud de onda dominante.
        - ``raw_std``, ``raw_iqr``: contraste de la imagen sin ecualizar.
    """
    # Cargamos vía PIL para soportar rutas Unicode en Windows sin errores de OpenCV
    with Image.open(ruta) as pil_img:
        rgb = np.asarray(pil_img.convert("RGB"))

    # Recorte del margen por lado (bandeja negra y tira LED)
    h, w = rgb.shape[:2]
    dx, dy = int(w * margen), int(h * margen)
    rgb = rgb[dy : h - dy, dx : w - dx]

    # Reescalado a la escala física común; INTER_AREA evita aliasing al reducir
    escala = ppm_objetivo / ppm_efectivo
    nuevo_w = max(8, int(round(rgb.shape[1] * escala)))
    nuevo_h = max(8, int(round(rgb.shape[0] * escala)))
    interp = cv2.INTER_AREA if escala < 1.0 else cv2.INTER_LINEAR
    rgb_res = cv2.resize(rgb, (nuevo_w, nuevo_h), interpolation=interp)
    gray_raw = cv2.cvtColor(rgb_res, cv2.COLOR_RGB2GRAY)  # uint8 en [0, 255]

    # CLAHE: ecualización por mosaicos 8x8 con límite de contraste, para igualar
    # la iluminación desigual entre fotos sin amplificar demasiado el ruido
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
    #    El kernel gaussiano debe ser impar y no mayor que el lado menor de la imagen.
    min_side = min(gray_eq.shape)
    max_k = min_side - 1 if min_side % 2 == 0 else min_side
    for mm_scale in (0.2, 0.63, 2.0, 6.3, 20.0):  # coinciden con tamices de la curva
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
    # Área de cada región en mm² y diámetro del círculo de igual área: d = 2 * sqrt(A / pi)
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


def extraer_atributos_clahe_limpios(
    ruta: Path | str,
    ppm_efectivo: float,
    margen: float = 0.15,
    ppm_objetivo: float = 4.5,
    sigma_pre_mm: float = 0.55,
) -> dict[str, float]:
    """Extrae 46 atributos CLAHE limpios contra ruido JPEG/sensor y mosaico físico.

    Mejora :func:`extraer_atributos_clahe_fisicos` en tres frentes para eliminar
    el desplazamiento de dominio entre cámaras comprimidas (`Motorola`/`Samsung`) y
    sensores nativos (`iPhone 14`/`16`):

    1. **Suavizado físico previo (`sigma_pre_mm`):** aplica un filtro gaussiano antes
       de CLAHE, gradientes, LBP y Otsu para igualar el detalle fino `< 0.6 mm`
       afectado por la compresión JPEG y la nitidez nativa.
    2. **Mosaico CLAHE físico (~35 mm por celda):** adapta ``tileGridSize`` a las
       dimensiones reales en mm para ser invariante a la relación de aspecto.
    3. **Escalas y contornos sin ruido:** usa LBP en ``0.8`` y ``2.0 mm``, GLCM en
       ``1.0`` y ``3.0 mm``, Canny desde ``0.63 mm`` y filtra motas Otsu ``< 0.40 mm²``.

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
    sigma_pre_mm : float, opcional
        Desviación estándar (en mm) del suavizado previo anti-JPEG.

    Devuelve
    --------
    dict[str, float]
        46 atributos de textura y morfometría en escala física:

        - ``lap_var``, ``grad_mean``, ``grad_std``, ``grad_p90`` (4).
        - ``lbp_0.8_{0..9}`` y ``lbp_2.0_{0..9}``: histogramas LBP a 0.8 y 2.0 mm (20).
        - ``glcm_{1.0,3.0}_{contrast,homogeneity,energy,correlation}`` (8).
        - ``edge_density_{0.63,2.0,6.3,20.0}mm`` (4).
        - ``blob_diam_{mean,median,p90,p98}_mm``, ``blob_area_frac_gt2mm``,
          ``blob_area_frac_gt6mm`` (fracción del área cubierta por regiones de
          diámetro >= 2 mm y >= 6.3 mm) y ``blob_count_per_mm2`` (7).
        - ``fft_dominant_scale_mm``, ``raw_std``, ``raw_iqr`` (3); los dos últimos se
          calculan sobre la imagen ya suavizada, antes de CLAHE.
    """
    # Cargamos vía PIL para soportar rutas Unicode en Windows sin errores de OpenCV
    with Image.open(ruta) as pil_img:
        rgb = np.asarray(pil_img.convert("RGB"))

    # Recorte del margen por lado (bandeja negra y tira LED)
    h, w = rgb.shape[:2]
    dx, dy = int(w * margen), int(h * margen)
    rgb = rgb[dy : h - dy, dx : w - dx]

    # Reescalado a la escala física común; INTER_AREA evita aliasing al reducir
    escala = ppm_objetivo / ppm_efectivo
    nuevo_w = max(8, int(round(rgb.shape[1] * escala)))
    nuevo_h = max(8, int(round(rgb.shape[0] * escala)))
    interp = cv2.INTER_AREA if escala < 1.0 else cv2.INTER_LINEAR
    rgb_res = cv2.resize(rgb, (nuevo_w, nuevo_h), interpolation=interp)
    gray_raw = cv2.cvtColor(rgb_res, cv2.COLOR_RGB2GRAY)

    # Suavizado físico anti-JPEG / nitidez de sensor antes de ecualizar y derivar
    ppm = ppm_objetivo
    gray_smooth = gaussian_filter(gray_raw.astype(np.float32), sigma=sigma_pre_mm * ppm)
    gray_u8 = np.clip(np.rint(gray_smooth), 0, 255).astype(np.uint8)  # CLAHE exige uint8

    # Mosaico físico (~35 mm por celda) invariante a la relación de aspecto de la cámara.
    # tileGridSize = (columnas, filas): ancho y alto en mm / 35, con mínimo 2 celdas.
    tx = max(2, int(round((nuevo_w / ppm) / 35.0)))
    ty = max(2, int(round((nuevo_h / ppm) / 35.0)))
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(tx, ty))
    gray_eq = clahe.apply(gray_u8)

    feats: dict[str, float] = {}

    # 1. Nitidez y gradientes locales
    feats["lap_var"] = float(cv2.Laplacian(gray_eq, cv2.CV_64F, ksize=3).var())
    gx = cv2.Sobel(gray_eq, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_eq, cv2.CV_64F, 0, 1, ksize=3)
    gmag = np.sqrt(gx**2 + gy**2)
    feats["grad_mean"] = float(gmag.mean())
    feats["grad_std"] = float(gmag.std())
    feats["grad_p90"] = float(np.percentile(gmag, 90))

    # 2. Local Binary Patterns en radios físicos sin ruido JPEG (0.8 mm y 2.0 mm)
    for r_mm in (0.8, 2.0):
        radius = max(1, int(round(ppm * r_mm)))
        lbp = local_binary_pattern(gray_eq, 8, radius, method="uniform")
        hist, _ = np.histogram(lbp, bins=10, range=(0, 10), density=True)
        for i, val in enumerate(hist):
            feats[f"lbp_{r_mm}_{i}"] = float(val)

    # 3. Matriz de co-ocurrencia (GLCM a 1.0 mm y 3.0 mm)
    for s_mm in (1.0, 3.0):
        step = max(1, int(round(ppm * s_mm)))
        glcm = graycomatrix(
            gray_eq,
            distances=[step],
            angles=[0, np.pi / 2],
            levels=256,
            symmetric=True,
            normed=True,
        )
        for prop in ("contrast", "homogeneity", "energy", "correlation"):
            feats[f"glcm_{s_mm}_{prop}"] = float(graycoprops(glcm, prop).mean())

    # 4. Densidad de bordes Canny multiescala (desde 0.63 mm)
    #    El kernel gaussiano debe ser impar y no mayor que el lado menor de la imagen.
    min_side = min(gray_eq.shape)
    max_k = min_side - 1 if min_side % 2 == 0 else min_side
    for mm_scale in (0.63, 2.0, 6.3, 20.0):
        ksize = max(1, int(round(ppm * mm_scale)))
        if ksize % 2 == 0:
            ksize += 1
        ksize = max(1, min(ksize, max_k))
        blurred = cv2.GaussianBlur(gray_eq, (ksize, ksize), 0)
        edges = cv2.Canny(blurred, 50, 150)
        feats[f"edge_density_{mm_scale}mm"] = float(edges.mean() / 255.0)

    # 5. Contornos Otsu filtrando motas menores a 0.40 mm² (~0.7 mm diámetro)
    _, thresh = cv2.threshold(gray_eq, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(thresh, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    areas_mm2 = np.asarray(
        [
            cv2.contourArea(c) / (ppm**2)
            for c in contours
            if (cv2.contourArea(c) / (ppm**2)) >= 0.40
        ],
        dtype=np.float64,
    )
    area_img_mm2 = (gray_eq.shape[0] * gray_eq.shape[1]) / (ppm**2)
    if len(areas_mm2) > 0:
        # Diámetro del círculo de igual área: d = 2 * sqrt(A / pi)
        diam_mm = 2.0 * np.sqrt(areas_mm2 / np.pi)
        feats["blob_diam_mean_mm"] = float(np.mean(diam_mm))
        feats["blob_diam_median_mm"] = float(np.median(diam_mm))
        feats["blob_diam_p90_mm"] = float(np.percentile(diam_mm, 90))
        feats["blob_diam_p98_mm"] = float(np.percentile(diam_mm, 98))
        feats["blob_area_frac_gt2mm"] = float(np.sum(areas_mm2[diam_mm >= 2.0]) / area_img_mm2)
        feats["blob_area_frac_gt6mm"] = float(np.sum(areas_mm2[diam_mm >= 6.3]) / area_img_mm2)
        feats["blob_count_per_mm2"] = float(len(diam_mm) / area_img_mm2)
    else:
        # Sin regiones válidas: se rellenan con 0 para mantener siempre las 46 columnas
        for k in (
            "blob_diam_mean_mm",
            "blob_diam_median_mm",
            "blob_diam_p90_mm",
            "blob_diam_p98_mm",
            "blob_area_frac_gt2mm",
            "blob_area_frac_gt6mm",
            "blob_count_per_mm2",
        ):
            feats[k] = 0.0

    # 6. Escala dominante FFT en mm y contraste residual de gray_u8
    feats["fft_dominant_scale_mm"] = _fft_escala_dominante_mm(gray_eq, ppm)
    raw_f = gray_u8.astype(np.float32) / 255.0
    feats["raw_std"] = float(np.std(raw_f))
    feats["raw_iqr"] = float(np.percentile(raw_f, 75) - np.percentile(raw_f, 25))
    return feats
