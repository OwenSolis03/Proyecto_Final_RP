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

```math
\text{EMD} = \sum_{i=1}^{10} |F_i - \hat{F}_i| \cdot (\log_{10}(x_{i+1}) - \log_{10}(x_i))
```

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

### Comparación Validación vs Leaderboard (Público y Privado)

| Experimento | Modelo / Atributos | LOOCV (EMD) | Cross-Camera CV (EMD) | LB Público | LB Privado | Notas |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `exp_01` | Curva promedio (sin fotos) | 90.06 | — | — | — | Referencia trivial |
| `exp_02` | Curva mediana (sin fotos) | 96.01 | — | — | — | Afectada por bimodalidad |
| `exp_03` | `Ridge(alpha=10)` + 11 textura gris (15%, 4.5 px/mm) | 45.22 | 55.99 | 73.6178 | 83.0887 | Primer envío válido |
| `exp_07` | Transferencia Unidad 6: `50% ResNet18(L2+L3) + 50% EffNet-B0(B3+B5)` | 41.89 | 42.98 | 87.2725 | 78.7494 | Desplazamiento JPEG (22–40% canales >1σ en iPhone) |
| `exp_08` | `ExtraTrees(300, d=4, L2)` + Set B (`18` DoG sin ruido `<0.7 mm`) | 42.24 | 45.35 | 72.3723 | 75.7758 | `0.0%` shift >1σ en iPhone |
| `exp_09` | `ExtraTrees(300, d=3, L1)` + Set B (`18` DoG sin ruido `<0.7 mm`) | **38.26** | 41.31 | 67.5446 | 69.1685 | Pérdida L1 alineada con EMD |
| `exp_10` | Ensamble Opción B (`50% ET L1 + 30% KNN L1 + 20% Ridge Variograma`) | 39.68 | **39.32** | 77.0599 | **66.3530** | **Mejor LB privado** (coherente con su bajo Cross-Cam CV) |
| `exp_11` | `ExtraTreesMedianaL1(300, d=3, mf=0.6)` + Set B | **37.36** | **38.89** | 73.7264 | 68.9155 | Muy estable en LB privado |
| `exp_12` | Especialistas Forma B2 (`ETmed` finos + `YScaledRidge H` gruesos) | 38.79 | 40.75 | 71.9906 | 73.0980 | Mejora en rocas grandes (público) |
| `exp_13` | Especialistas Forma B1 (`RegresionLogisticaEMD` finos + `ETmed` gruesos) | 38.40 | 40.86 | 68.4042 | **67.5310** | 2.º mejor LB privado |
| `exp_14` | `H Sample-Agg [mean, std]` + `YScaledRidge(alpha=100.0)` | 42.70 | 50.92 | 62.2027 | 73.6955 | Penalizado en privado por sesgo `_s` en arenas |
| `exp_15` | Blend `50% ET(L1, d=3)` + `50% H Sample-Agg YScaledRidge(100)` | 38.42 | 45.19 | 62.6510 | 68.7254 | Mejora `−4.97` pts sobre `exp_14` en privado |
| `exp_16` | `HC_clean` (media) `EnsambleCleanHC3` (`50% Logit + 30% YR + 20% ET`) | **38.35** | **40.52** | 59.1842 | 70.1147 | `CleanCLAHE` baja shift `37% → 2%` y elimina `_s` |
| `exp_17` | `HC_clean` (media) `50% Logit(65) + 50% SampleYScaledRidge(50)` | 40.24 | 42.15 | 54.9566 | 70.5206 | Sin árboles · Puesto `510` en público |
| `exp_20` | `HC_clean` (media) `70% SampleYScaledRidge(45) + 30% Probit(65)` + `RTL` | 40.88 | 43.11 | 55.9600 | 71.0199 | Rama lineal dominante con acote `RTL` |
| `exp_18` | `HC_clean` (media) `100% ProbitYScaledRidge(alpha=70)` + `RTL` | 39.12 | 40.91 | 50.8929 | 68.9234 | 2.º envío seleccionado (espacio log-normal) |
| **`exp_19`** | **`HC_clean` (media) `EspecialistaGradualProbitYR` + `RTL`** | 39.72 | 41.41 | **48.3624** | **68.1271** | **Envío final seleccionado · Puesto final `783` (`−14.96` pts vs baseline en privado)** |

*Discusión del hueco CV vs LB (y el shake-up Público → Privado):*
1. **Salto de dominio por compresión JPEG en CNNs (`exp_07`):** las fotos de entrenamiento (`Motorola`/`Samsung`) pesan ~0.5 MB (`JPEG quality=75`) mientras las de prueba (`iPhone 14/16`) pesan 8–11 MB. Aunque `ResNet18` y `EfficientNet-B0` no notaron cambio entre Motorola y Samsung (`Cross-Camera CV = 42.98`), en las fotos de iPhone entre el `22.1%` y `39.5%` de sus canales se salieron más de `1σ` (hasta `4.09σ`), empeorando ambos leaderboards (`87.27` público / `78.75` privado).
2. **Límite de extrapolación en árboles vs modelos lineales (`exp_09` vs `exp_14` y `exp_16` vs `exp_17`):** `ExtraTrees` promedia las 24 muestras de entrenamiento, por lo que nunca extrapola por debajo de `32.8%` en `<2 mm` para las rocas gigantes de `Muenster`. Quitar los árboles en `exp_17`–`exp_19` desplomó el LB público hasta `48.36`, y respecto a `exp_14` también mejoró el LB privado en `−5.57` puntos (`73.70 → 68.13`).
3. **Limpieza de `_s`, `CleanCLAHE`, espacio `Probit` y monotonía `RTL` (`exp_14` → `exp_19`):** eliminar las columnas `_s` (desplazadas `-1.60σ` en prueba al pasar de 2 cámaras en train a 1 sola cámara en test), aplicar `CleanCLAHE` (shift `37% → 2%`), proyectar `Y` al espacio log-normal `Probit` y aplicar monotonía `RTL` mejoró tanto el LB público (`62.20 → 48.36`, `−13.84` pts) como el LB privado (`73.70 → 68.13`, `−5.57` pts) y redujo el error privado en **`−14.96` puntos** respecto al baseline (`83.09 → 68.13`).
4. **Lección del *shake-up* con solo 10 muestras de prueba (`438 → 783`):** al dividirse las 10 muestras de prueba entre Leaderboard público y privado, la partición pública quedó dominada por las muestras gruesas extremas (donde la extrapolación lineal/Probit brilló con `48.36`), mientras la partición privada concentró más muestras de arena/intermedias en `iPhone 16`. De hecho, los dos modelos con mejor puntaje privado de toda la bitácora fueron **`exp_10` (`66.3530`, `Cross-Camera CV = 39.32`)** y **`exp_13` (`67.5310`, `Cross-Camera CV = 40.86`)**, confirmando una lección clásica de Reconocimiento de Patrones: cuando el conjunto de prueba es muy pequeño (`10` muestras), la validación **Cross-Camera CV** es un predictor mucho más fiable de generalización privada que el Leaderboard público.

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
7. **Atributos híbridos `DoG + CLAHE` agregados por muestra (`exp_14`, `exp_15`):** combinar nuestros 18 atributos DoG sin ruido fino con 30 atributos geométricos sobre `CLAHE` (implementados en [`src/atributos_clahe.py`](src/atributos_clahe.py)), agregados por muestra como `[mean, std]` y escalando `Y`, alcanzó `LB = 62.20270` (puesto `593 / 1,042`).
8. **Eliminación del sesgo `_s` + `CleanCLAHE` (`exp_16`, `exp_17`):** al sustituir `CLAHE` crudo por `extraer_atributos_clahe_limpios` (`46` atributos con suavizado previo `0.55 mm`, mosaico físico de `35 mm` y filtrado de motas Otsu `< 0.40 mm²`) y agregar únicamente por media de muestra (`64` cols sin `_s`), el desplazamiento en `iPhone` bajó de `37%` a `2%` (`Cross-Camera CV = 40.52`), llevando el LB a `59.18417` (`exp_16`) y **`54.95656`** sin árboles (`exp_17`, puesto `510 / 1,042`).
9. **Espacio `Probit` log-normal + Monotonía `RTL` + Especialista Gradual por Tamiz (`exp_18`–`exp_20`):** transformar la curva acumulada con `ndtri` (ley log-normal de granulometría) y aplicar monotonía de derecha a izquierda (`asegurar_curva_valida_rtl`) bajó a **`50.89285`** con `ProbitYScaledRidge(alpha=70)` puro (`exp_18`) y alcanzó nuestro mejor puntaje final de **`48.36236`** (**puesto `438 / 1,042`**) con `EspecialistaGradualProbitYR` (`exp_19`).

### Referencias y código externo adaptado

- **Libreta pública [`soil-grain-v4`](https://www.kaggle.com/code/krishnayadav456wrsty/soil-grain-v4?scriptVersionId=347775378) de Krishna Yadu:** de ella se adaptaron la ecualización local `CLAHE` (`clipLimit=2.0`, `tileGridSize=(8, 8)`), la medición de diámetros de grano mediante umbral de Otsu y contornos, la densidad de bordes Canny multiescala, `LBP`/`GLCM`, el escalado de salidas (`YScaledRidge`) y la agregación por muestra.
  - **Mejoras propias sobre esa referencia:** al evaluar la receta original sin cambios en `Cross-Camera CV`, su error explotó a `78.1–119.3` (con `43.3%` de atributos desplazados `>1σ` en iPhone, máx `3.91σ`). Al incorporar nuestro recorte rectangular del `15%` (sin tira LED ni bandeja), la corrección física real a `4.5 px/mm` con `ppm_efectivo`, el suavizado anti-JPEG `0.55 mm` con mosaico físico `35 mm` (`CleanCLAHE`), la eliminación de `_s` entre cámaras, el espacio `Probit` y la monotonía `RTL`, `Cross-Camera CV` bajó a **`40.91–41.41`** y el LB público cayó hasta **`48.36236`**.

## 5. El modelo final

El modelo que genera [`envios/submission.csv`](envios/submission.csv) en [`libretas/04-envio-final.ipynb`](libretas/04-envio-final.ipynb) es **`EspecialistaGradualProbitYR`** ([`src/modelos.py`](src/modelos.py)) entrenado a nivel muestra (`24 × 64`, solo medias sin `_s`) sobre atributos híbridos limpios `HC_clean`:

- **Preprocesamiento:** recorte rectangular del `15%` por lado, reescalado físico a `4.5 px/mm` con `ppm_efectivo`, escala de grises y suavizado anti-JPEG/sensor (`sigma = 0.55 mm`) antes de `CLAHE`.
- **Atributos `HC_clean` (`64` por foto → promediados por `sample_id`):**
  - `18` atributos `Set B` (`extraer_set_b_dog18`): pirámide DoG en milímetros (`≥ 0.7 mm`) y bandas radiales FFT.
  - `46` atributos `CleanCLAHE` (`extraer_atributos_clahe_limpios`): mosaico físico CLAHE (`~35 mm`), Laplaciano/Sobel, `LBP` (`0.8` y `2.0 mm`), `GLCM` (`1.0` y `3.0 mm`), bordes Canny (`0.63` a `20 mm`), contornos Otsu filtrados (`≥ 0.40 mm²`, incluyendo fracción de área `≥ 2 mm` y `≥ 6.3 mm`), escala dominante FFT en `mm` y contraste (`std`, `iqr`).
- **Arquitectura e hiperparámetros:** transición gradual por tamiz (`PESOS_SIGMOIDE = [0.25, 0.25, 0.25, 0.25, 0.45, 0.65, 0.85, 0.90, 0.95, 1.00, 1.00]`) entre `SampleYScaledRidge(alpha=45.0)` en tamices sub-píxel (evita inflar colas finas en rocas) y `0.5 ProbitYScaledRidge(alpha=65.0, eps=0.25) + 0.5 LogitYScaledRidge(alpha=55.0, eps=0.5)` en tamices gruesos (extrapola rocas `6.3–20 mm` y satura arenas limpias hacia `100%`), seguido de monotonía de derecha a izquierda (`asegurar_curva_valida_rtl`).
- **Tiempo de entrenamiento:** `< 0.1 s` para ajustar el modelo final sobre las 24 muestras (`~2 min` en total incluyendo extracción de atributos y validación completa de los candidatos).

## 6. El resultado

- **Puntuación pública final (`exp_19`):** **`48.36236`** (mejora de **`−25.26` puntos** frente al baseline inicial de `73.61778`)
- **Puntuación privada final (`exp_19`):** **`68.12709`** (mejora de **`−14.96` puntos** frente al baseline inicial de `83.08865`; segundo envío seleccionado `exp_18`: `68.92341`; mejor envío histórico en privado `exp_10`: `66.35303`)
- **Lugar final en la tabla privada:** **`783`** (`−341` en el *shake-up* general al pasar de la partición pública a la privada con solo 10 muestras de prueba; en la tabla pública se alcanzó el puesto `438`)
- **Capturas oficiales:** [`leaderboard/leaderboard_privado_puesto_783.jpg`](leaderboard/leaderboard_privado_puesto_783.jpg), [`leaderboard/submissions_privado_top.jpg`](leaderboard/submissions_privado_top.jpg) y [`leaderboard/leaderboard_final_puesto_438.jpg`](leaderboard/leaderboard_final_puesto_438.jpg).

![Posición final en el Leaderboard Privado de Kaggle (puesto 783, puntaje privado 68.12709)](leaderboard/leaderboard_privado_puesto_783.jpg)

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
