# Proyecto Integrador · Reconocimiento de Patrones (UNISON)

Predicción de la distribución granulométrica (curva acumulada de tamaños de grano) de muestras de suelo a partir de fotografías tomadas con distintos teléfonos celulares, utilizando técnicas de visión por computadora clásica, normalización de escala física (`ppm`) y modelos de aprendizaje automático regularizados.

- **Competencia:** [Predicting Soil Grain Size Distributions from Images](https://www.kaggle.com/competitions/soil-grain-size-from-photos)
- **Repositorio:** https://github.com/OwenSolis03/Proyecto_Final_RP
- **Integrante:** Owen Adiel Solis Zatarain ([OwenSolis03](https://github.com/OwenSolis03))
- **Usuario de Kaggle:** `owensolis`
- **Licencia:** [MIT](LICENSE)

---

## 1. El problema

A partir de fotografías de muestras de suelo, se debe predecir la **curva granulométrica acumulada** en 11 diámetros de tamiz definidos por la norma DIN EN ISO 14688-1 (`0.002`, `0.0063`, `0.02`, `0.063`, `0.2`, `0.63`, `2`, `6.3`, `20`, `63`, `200` mm). Cada columna representa el porcentaje acumulado de masa (`0` a `100`) con partículas de diámetro menor o igual al tamiz.

- **Métrica oficial:** Distancia de Wasserstein-1 / *Earth Mover's Distance* (EMD) ponderada logarítmicamente:

  $$
  \text{EMD} = \sum_{i=1}^{10} |F_i - \hat{F}_i| \cdot \left(\log_{10}(x_{i+1}) - \log_{10}(x_i)\right)
  $$

  donde $F_i$ y $\hat{F}_i$ están en porcentaje (`0` a `100`).
- **Por qué tiene sentido esta métrica:** mide el área entre la curva acumulada real y la predicha en escala logarítmica; penaliza mucho más confundir partículas muy finas con grava gruesa que cometer pequeños errores entre tamices vecinos, y `0` representa una predicción exacta.
- **Restricciones del envío:** todos los valores deben estar en `[0, 100]`, formar una secuencia monótona no decreciente por fila y terminar en `100.0` en `200 mm`.

## 2. Los datos

Hallazgos principales de [`libretas/01-exploracion.ipynb`](libretas/01-exploracion.ipynb) que guiaron directamente el preprocesamiento y la validación:

- **Estructura por grupos:** hay **24 muestras** en entrenamiento (`127` fotos en total, entre 3 y 8 fotos por muestra) y **10 muestras** en prueba (`35` fotos en total, entre 3 y 5 fotos por muestra). No existen valores faltantes y todas las curvas cumplen las restricciones de la competencia.
- **Distribución bimodal de suelos:** las 24 muestras de entrenamiento se concentran en dos grandes grupos (11 suelos finos con $D_{50} \le 0.21$ mm y 11 gravas/suelos gruesos con $D_{50} \ge 2.4$ mm, con solo 2 muestras intermedias). La mayor variación está entre `0.063 mm` y `2 mm`, mientras `63 mm` y `200 mm` casi siempre valen `100%`.
- **Cambio de escala física (`ppm` efectivo) entre train y test:** `ppm_updated.csv` reporta los píxeles por milímetro nominales de cada cámara, pero 124 de las 127 fotos de entrenamiento (`Motorola Edge` y `Samsung A52`) fueron reducidas antes de subirse (`~4.55–4.60 px/mm`), mientras que las 35 fotos de prueba (`iPhone 14` y `iPhone 16`) vienen en resolución nativa (`13.94` y `19.53 px/mm`, **3× a 4.3× más píxeles por mm**). Por ello normalizamos todas las imágenes a una escala física común de **`4.5 px/mm`**.
- **Bordes de bandeja y tira LED:** en las fotos originales aparecen el marco negro de la bandeja y una tira LED blanca en la parte superior de `Samsung A52`. Al comparar recortes rectangulares de 10% vs 15%, un **recorte rectangular del 15% por lado** limpia todas las cámaras manteniendo las piedras grandes hacia los costados.
- **Sesgo de color y brillo por cámara:** las fotos de `Samsung A52` y `Motorola Edge 60` son 4 a 5 veces más cálidas (`R - B` de `0.13–0.15`) que los `iPhone` de prueba (`~0.03`), y `Motorola Edge` es más oscuro. Por ello descartamos color RGB crudo y nos enfocamos en **atributos de textura en escala de grises**.

## 3. La validación

Usamos **dos esquemas de validación complementarios** implementados en [`src/validacion.py`](src/validacion.py):

1. **Leave-One-Sample-Out (`LOOCV_sample_id_24`):** 24 folds donde en cada iteración se dejan fuera **todas** las fotos de 1 muestra, se predice cada foto y se promedia para obtener 1 curva por `sample_id` antes de calcular la EMD oficial. Esto evita cualquier fuga entre fotos de la misma muestra e imita la evaluación por muestra de Kaggle.
2. **Cross-Camera CV (`Motorola Edge ↔ Samsung A52`):** aprovechando que 21 muestras de entrenamiento tienen fotos en ambas cámaras, entrenamos solo con una cámara y evaluamos en la otra excluyendo siempre la misma muestra. Esto mide directamente la robustez frente a **cámaras nunca vistas** (como `iPhone 14` y `iPhone 16` en prueba).

### Comparación Validación vs Leaderboard Público

| Experimento | Modelo / Atributos | LOOCV (EMD) | Cross-Camera CV (EMD) | LB Público | Notas |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `exp_01` | Curva promedio (sin fotos) | 90.06 | — | — | Referencia trivial |
| `exp_02` | Curva mediana (sin fotos) | 96.01 | — | — | Afectada por bimodalidad |
| `exp_03` | `Ridge(alpha=10)` + 11 textura gris (15%, 4.5 px/mm) | 45.22 | 55.99 | **73.6178** | Primer envío válido |
| `exp_07` | Transferencia Unidad 6: `50% ResNet18(L2+L3) + 50% EffNet-B0(B3+B5)` | 41.89 | 42.98 | **87.2725** | Desplazamiento JPEG (22–40% canales >1σ en iPhone) |
| `exp_08` | `ExtraTrees(300, d=4, L2)` + Set B (`18` DoG sin ruido `<0.7 mm`) | 42.24 | 45.35 | **72.3723** | `0.0%` shift >1σ en iPhone · Puesto `743 / 1,042` |
| `exp_09` | `ExtraTrees(300, d=3, L1)` + Set B (`18` DoG sin ruido `<0.7 mm`) | **38.26** | 41.31 | **67.5446** | Pérdida L1 alineada con EMD · Puesto `672 / 1,042` |
| `exp_10` | Ensamble Opción B (`50% ET L1 + 30% KNN L1 + 20% Ridge Variograma`) | 39.68 | 39.32 | **77.0599** | Perdió contraste absoluto útil en iPhone 16 |
| `exp_11` | `ExtraTreesMedianaL1(300, d=3, mf=0.6)` + Set B | **37.36** | **38.89** | **73.7264** | Mediana entre árboles empuja `Audorfring` a 52.9% |
| `exp_12` | Especialistas Forma B2 (`ETmed` finos + `YScaledRidge H` gruesos) | 38.79 | 40.75 | **71.9906** | Mejora `−1.74` pts sobre `exp_11` en rocas grandes |
| `exp_13` | Especialistas Forma B1 (`RegresionLogisticaEMD` finos + `ETmed` gruesos) | 38.40 | 40.86 | **68.4042** | Mejora `−5.32` pts sobre `exp_11` en tamices finos |
| **`exp_14`** | **`H Sample-Agg [mean, std]` + `YScaledRidge(alpha=100.0)`** | 42.70 | 50.92 | **62.2027** | **Mejor puntaje actual · Puesto `593 / 1,042`** |
| `exp_15` | Blend `50% ET(L1, d=3)` + `50% H Sample-Agg YScaledRidge(100)` | 38.42 | 45.19 | **62.6510** | Excelente equilibrio LOOCV / LB |

*Discusión del hueco CV vs LB:*
1. **Salto de dominio por compresión JPEG en CNNs (`exp_07`):** las fotos de entrenamiento (`Motorola`/`Samsung`) pesan ~0.5 MB mientras las de prueba (`iPhone 14/16`) pesan 8–11 MB. Aunque `ResNet18` y `EfficientNet-B0` no notaron cambio entre Motorola y Samsung (`Cross-Camera CV = 42.98`), en las fotos de iPhone entre el `22.1%` y `39.5%` de sus canales se salieron más de `1σ` (hasta `4.09σ`), empeorando el LB a `87.27`.
2. **Límite de extrapolación en árboles vs modelos lineales (`exp_09` vs `exp_14`):** `ExtraTrees` promedia las 24 muestras de entrenamiento, por lo que nunca predice por debajo de `32.8%` en `<2 mm` para las rocas gigantes de `Muenster` ni por debajo de `49.6%` en `<0.063 mm` para las arenas de `Kleinkummerfeld`. En cambio, `YScaledRidge(alpha=100)` sobre los atributos híbridos agregados por muestra sí logra extrapolar hacia esos extremos (`Muenster <2 mm = 8.1%`, `Kleinkummerfeld <0.063 mm = 33.0%`), bajando el LB en `−5.34` puntos (`67.54 → 62.20`).

## 4. La línea base y la ruta de mejora

Registro cronológico completo (incluyendo ablations y experimentos que **no** funcionaron) en [`experimentos.csv`](experimentos.csv):

1. **Línea base trivial (`exp_01`, `exp_02`):** predecir la curva promedio obtiene `LOOCV = 90.06` (la mediana sube a `96.01` por la distribución bimodal de suelos).
2. **Primera línea base con imágenes (`exp_03`):** `Ridge(alpha=10)` con 11 atributos clásicos en escala de grises (`15%` recorte, `4.5 px/mm`, sin RGB) baja `LOOCV` a `45.22` (`Cross-Camera CV = 55.99`, `LB = 73.62`).
3. **Ablations negativos (`exp_04`–`exp_06`, `exp_10`):**
   - Quitar la normalización por `ppm` empeora `LOOCV` (`41.50 → 43.87`).
   - Agregar color RGB crudo engaña en `LOOCV` (`39.94`) pero dispara `Cross-Camera CV` a `58.43` (`Moto → Samsung = 71.84`).
   - `LightGBM` sobreajusta con 24 muestras (`Cross-Camera CV = 60.47`).
   - Dividir por la `std` global o usar cocientes invariantes puros borra la señal real de bajo contraste en `iPhone 16` (`exp_10`: `LB = 77.06`).
4. **Transferencia Unidad 6 (`exp_07`):** congelar capas intermedias (`ResNet18 L2+L3`, `EfficientNet-B0 B3+B5`) supera ampliamente a usar la última capa (`Cross-Camera CV = 42.98` vs `57.49`), pero sufre en Kaggle (`87.27`) por la diferencia de compresión JPEG entre train y test.
5. **Filtrado de ruido `<0.7 mm` + pérdida L1 (`exp_08`, `exp_09`):** eliminar las bandas DoG/FFT menores a `0.7 mm` deja `0.0%` de atributos desplazados `>1σ` en iPhone (`LB = 72.37`), y cambiar la pérdida del árbol de L2 a L1 (`criterion="absolute_error"`, `max_depth=3`) baja a **`LB = 67.54`**.
6. **Regresión Logística Multinomial `Softmax-EMD` y Especialistas por Tamiz (`exp_12`, `exp_13`):** predecir 11 incrementos positivos con `softmax` y suma acumulada optimizando directamente la EMD oficial reduce `−5.32` puntos sobre `exp_11` en los tamices finos (`73.73 → 68.40`).
7. **Atributos híbridos `DoG + CLAHE` agregados por muestra (`exp_14`, `exp_15`):** combinar nuestros 18 atributos DoG sin ruido fino con 30 atributos geométricos sobre `CLAHE` (implementados en [`src/atributos_clahe.py`](src/atributos_clahe.py)), agregados por muestra como `[mean, std]` y escalando `Y`, alcanza **`LB = 62.20270` (puesto `593 / 1,042`)**.

### Referencias y código externo adaptado

- **Libreta pública [`soil-grain-v4`](https://www.kaggle.com/code/krishnayadav456wrsty/soil-grain-v4?scriptVersionId=347775378) de Krishna Yadu:** de ella se adaptaron la ecualización local `CLAHE` (`clipLimit=2.0`, `tileGridSize=(8, 8)`), la medición de diámetros de grano mediante umbral de Otsu y contornos, la densidad de bordes Canny multiescala, `LBP`/`GLCM`, el escalado de salidas (`YScaledRidge`) y la agregación `[mean, std]` por muestra.
  - **Mejoras propias sobre esa referencia:** al evaluar la receta original sin cambios en `Cross-Camera CV`, su error explotó a `78.1–119.3` (con `43.3%` de atributos desplazados `>1σ` en iPhone, máx `3.91σ`). Al incorporar nuestro recorte rectangular del `15%` (sin tira LED ni bandeja), la corrección física real a `4.5 px/mm` con `ppm_efectivo`, la eliminación del brillo medio crudo y la validación estricta sin fugas dentro de cada *fold*, el desplazamiento se redujo y `Cross-Camera CV` bajó a `50.92` (`45.19` en blend con `ET L1`).

## 5. El modelo final

El modelo que genera [`envios/submission.csv`](envios/submission.csv) en [`libretas/04-envio-final.ipynb`](libretas/04-envio-final.ipynb) es **`YScaledRidge(alpha=100.0)`** (`src/modelos.py`) entrenado a nivel muestra (`24 × 96`) sobre atributos híbridos:

- **Preprocesamiento:** recorte rectangular del `15%` por lado, reescalado físico a `4.5 px/mm` con `ppm_efectivo` y escala de grises.
- **Atributos (`48` por foto → `96` por muestra con `[mean, std]`):**
  - `18` atributos `Set B` (`extraer_set_b_dog18`): pirámide DoG en milímetros (`≥ 0.7 mm`) y bandas radiales FFT.
  - `30` atributos `CLAHE-Físicos` (`extraer_atributos_clahe_fisicos`): Laplaciano, gradientes Sobel, `LBP` (a `0.5 mm`), `GLCM` (a `1.0 mm`), bordes Canny en los 5 tamices físicos (`0.2` a `20 mm`), diámetros equivalentes de granos con Otsu, escala dominante FFT en `mm` y contraste crudo (`std`, `iqr`).
- **Hiperparámetros y selección:** `alpha = 100.0` elegido comparando `alpha ∈ {10, 30, 100}` en `Cross-Camera CV` (`58.31 → 53.41 → 50.92`, menor sobreajuste entre cámaras) y estandarizando tanto `X` como `Y`.
- **Tiempo de entrenamiento:** `< 0.1 s` para ajustar `YScaledRidge(alpha=100.0)` sobre las 24 muestras (`~1–2 min` en total incluyendo la extracción de atributos de las 162 fotos).

## 6. El resultado

- **Puntuación pública actual:** **`62.20270`** (`exp_14`, en progreso respecto al baseline inicial de `73.61778`)
- **Puntuación privada:** *(pendiente del cierre oficial de la competencia)*
- **Lugar actual en la tabla:** **`593` de `1,042` equipos** (progresión: `743 → 672 → 593`)
- **Capturas:** Ver carpeta `leaderboard/`.

## 7. Qué haríamos con más tiempo

1. Afinar el ensamble y la regularización a nivel muestra (`mean` solo vs `[mean, std]`, `PLS`, `ElasticNet` y `RegresionLogisticaEMD` a nivel muestra).
2. Unificar la compresión JPEG / nitidez antes de extraer atributos de CNNs preentrenadas (Unidad 6) para evitar el desplazamiento de dominio entre fotos comprimidas de entrenamiento y fotos nativas de prueba.
3. Incorporar aumento de datos por rotaciones y recortes múltiples por foto para ampliar las `24` muestras efectivas.

## 8. Equipo y uso de IA

- **Integrante único:** **Owen Adiel Solis Zatarain** (GitHub: `OwenSolis03`, Kaggle: `owensolis`) — responsable de la exploración, diseño de validación, selección de preprocesamiento, ejecución de experimentos, envíos a Kaggle y documentación.
- **Uso de asistentes de IA:** se utilizó un asistente de IA como apoyo para estructurar el repositorio, escribir código modular y discutir alternativas de validación, preprocesamiento y atributos. Cada decisión técnica (métrica oficial, recorte del 15%, normalización por `ppm` efectivo, descarte de RGB y diseño de validación) fue revisada, aprobada y comprendida por el autor.

## 9. Cómo reproducirlo

Requisitos previos: tener instalado [`uv`](https://docs.astral.sh/uv/) y credenciales válidas de la API de Kaggle (`~/.kaggle/access_token`, `~/.kaggle/kaggle.json` o variables `KAGGLE_USERNAME` y `KAGGLE_KEY`).

```bash
# 1. Clonar el repositorio e instalar dependencias con versiones fijadas
git clone https://github.com/OwenSolis03/Proyecto_Final_RP.git
cd Proyecto_Final_RP
uv sync

# 2. Descargar y descomprimir los datos de la competencia
uv run python datos/descargar.py

# 3. Ejecutar las libretas en orden
uv run jupyter notebook
```

El archivo final `submission.csv` se genera en `envios/submission.csv` al ejecutar `libretas/04-envio-final.ipynb`.
