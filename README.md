# Proyecto Integrador · Reconocimiento de Patrones (UNISON)

**Competencia:** [Predicting Soil Grain Size Distributions from Images](https://www.kaggle.com/competitions/soil-grain-size-from-photos)  
**Licencia:** [MIT](LICENSE)  
**Usuarios de Kaggle:**
- `@TU_USUARIO_KAGGLE` *(actualizar antes de la entrega)*

---

## 1. El problema

*(Por completar tras la exploración)*  
Predecir la curva granulométrica acumulada de una muestra de suelo (porcentaje de masa con diámetro menor o igual a 11 tamaños de tamiz: `0.002`, `0.0063`, `0.02`, `0.063`, `0.2`, `0.63`, `2.0`, `6.3`, `20`, `63`, `200` mm) a partir de fotografías de la muestra.

- **Métrica:** Distancia de Wasserstein (Earth Mover's Distance, EMD) entre la curva acumulada real y la predicha.
- **Por qué tiene sentido:** Al evaluar curvas acumuladas ordenadas por tamaño de grano, el error penaliza más confundir partículas muy finas con grava gruesa que cometer errores entre tamices vecinos.
- **Restricciones del envío:** Valores en `[0, 100]`, secuencia monótona no decreciente y último valor (`200` mm) igual a `100.0`.

## 2. Los datos

*(Documentar aquí los hallazgos de `libretas/01-exploracion.ipynb`: número de muestras, cámaras, resoluciones, distribuciones de las curvas, faltantes, diferencias entre entrenamiento y prueba, y cómo esos hallazgos guiaron la validación y los atributos).*

## 3. La validación

*(Documentar aquí la estrategia de partición sin fugas —por muestra / por cámara—, por qué imita la evaluación de la competencia y la tabla comparativa entre CV y Leaderboard público).*

| Experimento | Modelo | CV (EMD) | LB Público | LB Privado | Notas |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `exp_00` | Línea base (curva promedio) | — | — | — | Por llenar |

## 4. La línea base y la ruta de mejora

*(Resumir aquí la línea base, cada mejora medida una por una y los experimentos que **no** funcionaron. Detalle completo en `experimentos.csv`).*

## 5. El modelo final

*(Describir el modelo final, sus hiperparámetros, cómo se eligieron con validación y su tiempo de entrenamiento).*

## 6. El resultado

- **Puntuación pública:** *(por completar)*
- **Puntuación privada:** *(por completar)*
- **Lugar equivalente:** *(por completar)* de *(total)* equipos
- **Capturas:** Ver carpeta `leaderboard/`.

## 7. Qué haríamos con más tiempo

*(Ideas concretas de mejora que quedaron pendientes).*

## 8. Equipo y uso de IA

- **Integrantes y responsabilidades:**
  - *(Nombre / usuario de GitHub y Kaggle)*: ...
- **Uso de asistentes de IA:**
  - Se utilizó un asistente de IA para apoyar la estructuración inicial del repositorio, plantillas de código y documentación. Todo el código, las decisiones de validación y los experimentos fueron revisados y comprendidos por el equipo.

## 9. Cómo reproducirlo

Requisitos previos: tener instalado [`uv`](https://docs.astral.sh/uv/) y credenciales válidas de la API de Kaggle (`~/.kaggle/kaggle.json` o variables `KAGGLE_USERNAME` y `KAGGLE_KEY`).

```bash
# 1. Clonar el repositorio e instalar dependencias con versiones fijadas
git clone <URL_DEL_REPOSITORIO>
cd Proyecto_Final_RP
uv sync

# 2. Descargar y descomprimir los datos de la competencia
uv run python datos/descargar.py

# 3. Ejecutar las libretas en orden (o el flujo final de envío)
uv run jupyter notebook
```

El archivo final `submission.csv` se genera en `envios/submission.csv` al ejecutar `libretas/04-envio-final.ipynb`.
