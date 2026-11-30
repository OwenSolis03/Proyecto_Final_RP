"""Constantes y rutas globales del proyecto.

Centraliza la semilla aleatoria, las rutas de datos/envíos/bitácora y la definición
de las 11 columnas objetivo (tamices) de la competencia, para que todos los módulos
y libretas usen exactamente los mismos valores.
"""

from pathlib import Path
import numpy as np

# Semilla global para reproducibilidad (numpy, scikit-learn y torch).
SEED = 42

# Raíz del repositorio (este archivo vive en <raíz>/src/config.py).
ROOT_DIR = Path(__file__).resolve().parents[1]
# Carpeta de datos y subcarpeta con los archivos crudos descargados de Kaggle.
DATA_DIR = ROOT_DIR / "datos"
RAW_DATA_DIR = DATA_DIR / "raw"
# Carpeta donde se guardan los CSV de envío a Kaggle.
SUBMISSIONS_DIR = ROOT_DIR / "envios"
# Bitácora con una fila por experimento (CV, LB público/privado y notas).
EXPERIMENTS_CSV = ROOT_DIR / "experimentos.csv"

# Nombres de las columnas objetivo: diámetro de cada tamiz en mm (como texto,
# tal como aparecen en los CSV oficiales). Cada valor es el porcentaje acumulado
# que pasa por ese tamiz; la curva va de 0.002 mm (arcilla) a 200 mm (bloques).
TARGET_COLS = [
    "0.002",
    "0.0063",
    "0.02",
    "0.063",
    "0.2",
    "0.63",
    "2",
    "6.3",
    "20",
    "63",
    "200",
]

# Los mismos diámetros como arreglo numérico (mm); se usan para los pesos log10 de la EMD.
SIEVE_DIAMETERS_MM = np.array([float(c) for c in TARGET_COLS], dtype=np.float64)
