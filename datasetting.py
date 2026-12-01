"""Compatibility shim: the loader now lives in `ecobicis_proyecto.data`.

Existing notebooks keep working with `from datasetting import cargar_datos`.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from ecobicis_proyecto.data import *  # noqa: E402,F401,F403
from ecobicis_proyecto.data import (  # noqa: E402,F401  (names starting with _ / explicit re-exports)
    DATA_DIR, RUTA_VIAJES, RUTA_ESTACIONES, RUTA_OCTUBRE, RUTA_GBFS, FERIADOS, CIERRE_BUENAVISTA,
)
