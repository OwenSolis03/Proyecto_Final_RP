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

  $$\text{EMD} = \sum_{i=1}^{10} |F_i - \hat{F}_i| \cdot \bigl(\log_{10}(x_{i+1}) - \log_{10}(x_i)\bigr)$$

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
| `exp_03` | `Ridge(alpha=10)` + 11 textura gris (15%, 4.5 px/mm) | 45.22 | 55.99 | **73.62** | Primer envío válido |

*Discusión del hueco CV vs LB:* En `exp_03`, el error sube de `45.22` (LOOCV) a `55.99` (Cross-Camera CV) y a `73.62` en Kaggle porque las fotos de prueba provienen de cámaras nunca vistas (`iPhone 14/16`) con distinta nitidez, compresión y contraste. *(Tabla por actualizar conforme probemos mejoras en `03-modelos.ipynb`).*

## 4. La línea base y la ruta de mejora

*(En progreso — registro completo en [`experimentos.csv`](experimentos.csv)).*

- **Línea base trivial (`exp_01`):** predecir la curva promedio obtiene `LOOCV = 90.06`.
- **Primera línea base con imágenes (`exp_03`):** `Ridge(alpha=10)` con 11 atributos de textura en escala de grises baja `LOOCV` a `45.22` (`Cross-Camera CV = 55.99`, `LB Público = 73.62`).
- **Textura multiescala (DoG en mm + FFT) con normalización de contraste (`normalizar_std=True`):** mejora ambas validaciones a `LOOCV = 42.39` y `Cross-Camera CV = 50.35`.

## 5. El modelo final

*(Por completar al finalizar `libretas/03-modelos.ipynb` y `libretas/04-envio-final.ipynb`).*

## 6. El resultado

*(Por completar tras el envío final).*

- **Puntuación pública:** *(por actualizar con envío final; baseline actual: `73.61778`)*
- **Puntuación privada:** *(pendiente del cierre de la competencia)*
- **Lugar en la tabla:** *(por actualizar)*
- **Capturas:** Ver carpeta `leaderboard/`.

## 7. Qué haríamos con más tiempo

*(Por completar al cerrar el modelado).*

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
