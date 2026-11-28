"""Descarga y descomprime los datos de la competencia desde la API de Kaggle."""

from __future__ import annotations

import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

COMPETITION = "soil-grain-size-from-photos"
ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT_DIR / "datos" / "raw"


def verificar_credenciales() -> None:
    """Verifica que existan credenciales de Kaggle antes de descargar."""
    import os

    kaggle_dir = Path.home() / ".kaggle"
    kaggle_json = kaggle_dir / "kaggle.json"
    access_token = kaggle_dir / "access_token"

    tiene_env = bool(os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"))
    tiene_token = bool(os.environ.get("KAGGLE_API_TOKEN"))
    if not (kaggle_json.exists() or access_token.exists() or tiene_env or tiene_token):
        print(
            "ERROR: No se encontraron credenciales de Kaggle.\n"
            "Configura ~/.kaggle/access_token, ~/.kaggle/kaggle.json\n"
            "o exporta KAGGLE_API_TOKEN / KAGGLE_USERNAME y KAGGLE_KEY antes de volver a ejecutar.",
            file=sys.stderr,
        )
        sys.exit(1)


def descargar_datos() -> None:
    """Descarga el archivo zip de la competencia y lo descomprime en datos/raw."""
    verificar_credenciales()
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    kaggle_exe = shutil.which("kaggle")
    if kaggle_exe is None:
        print(
            "ERROR: No se encontró el comando 'kaggle' en el entorno actual.\n"
            "Ejecuta primero: uv sync\n"
            "Y luego corre este script con: uv run python datos/descargar.py",
            file=sys.stderr,
        )
        sys.exit(1)

    cmd = [
        kaggle_exe,
        "competitions",
        "download",
        "-c",
        COMPETITION,
        "-p",
        str(RAW_DIR),
    ]
    print(f"Descargando competencia '{COMPETITION}' en {RAW_DIR}...")
    resultado = subprocess.run(cmd, check=False)
    if resultado.returncode != 0:
        print(
            "\nLa descarga falló. Asegúrate de haber aceptado las reglas de la competencia en:\n"
            f"https://www.kaggle.com/competitions/{COMPETITION}/rules",
            file=sys.stderr,
        )
        sys.exit(resultado.returncode)

    zip_path = RAW_DIR / f"{COMPETITION}.zip"
    if zip_path.exists():
        print(f"Descomprimiendo {zip_path.name}...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(RAW_DIR)
        zip_path.unlink()
        print("Datos descargados y descomprimidos correctamente.")
    else:
        print("Descarga completada (no se encontró archivo .zip para descomprimir).")


if __name__ == "__main__":
    descargar_datos()
