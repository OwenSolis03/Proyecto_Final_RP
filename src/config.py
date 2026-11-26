"""Constantes y rutas globales del proyecto."""

from pathlib import Path
import numpy as np

SEED = 42

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "datos"
RAW_DATA_DIR = DATA_DIR / "raw"
SUBMISSIONS_DIR = ROOT_DIR / "envios"
EXPERIMENTS_CSV = ROOT_DIR / "experimentos.csv"

TARGET_COLS = [
    "0.002",
    "0.0063",
    "0.02",
    "0.063",
    "0.2",
    "0.63",
    "2.0",
    "6.3",
    "20",
    "63",
    "200",
]

SIEVE_DIAMETERS_MM = np.array([float(c) for c in TARGET_COLS], dtype=np.float64)
