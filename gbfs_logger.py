"""Guarda cada N minutos la disponibilidad de bicis del feed GBFS de Ecobici.

El feed solo da el estado actual (se refresca cada ~10 s) y no guarda historia, asi que hay que
registrarlo para tener datos medidos. Por defecto guarda las 8 estaciones de Buenavista.

Uso:
    python gbfs_logger.py            # una lectura cada 5 min, hasta Ctrl+C
    python gbfs_logger.py --once     # una sola lectura (para probar)
    python gbfs_logger.py --all      # las 677 estaciones
"""
import argparse
import csv
import json
import time
import urllib.request
from datetime import datetime
from pathlib import Path

BASE = "https://gbfs.mex.lyftbikes.com/gbfs/en/"
CLUSTER = [271, 266, 273, 548, 268, 547, 264, 176]
CAMPOS = ["hora_local", "feed_actualizado", "estacion", "bicis", "puertos_libres",
          "bicis_danadas", "puertos_danados", "rentas", "devoluciones", "ultimo_reporte"]


def leer(nombre):
    req = urllib.request.Request(BASE + nombre + ".json", headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


def numero(short_name):
    try:
        return int(str(short_name).split("-")[0])
    except ValueError:
        return None


def lecturas(num_por_id, quiero):
    estado = leer("station_status")
    ahora = datetime.now().isoformat(timespec="seconds")
    for e in estado["data"]["stations"]:
        n = num_por_id.get(e["station_id"])
        if n is None or (quiero and n not in quiero):
            continue
        yield [ahora, estado["last_updated"], n, e["num_bikes_available"], e["num_docks_available"],
               e["num_bikes_disabled"], e["num_docks_disabled"], int(e["is_renting"]), int(e["is_returning"]),
               e["last_reported"]]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--once", action="store_true", help="una sola lectura y salir")
    p.add_argument("--all", action="store_true", help="guardar las 677 estaciones, no solo Buenavista")
    p.add_argument("--interval", type=int, default=300, help="segundos entre lecturas (default 300)")
    p.add_argument("--out", type=Path, default=Path(__file__).parent / "data" / "gbfs_status_log.csv")
    a = p.parse_args()

    info = leer("station_information")["data"]["stations"]
    num_por_id = {s["station_id"]: numero(s["short_name"]) for s in info}
    quiero = None if a.all else set(CLUSTER)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    nuevo = not a.out.exists()
    with open(a.out, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if nuevo:
            w.writerow(CAMPOS)
        while True:
            try:
                filas = list(lecturas(num_por_id, quiero))
                w.writerows(filas)
                f.flush()
                print(f"{datetime.now():%Y-%m-%d %H:%M:%S}  {len(filas)} estaciones guardadas en {a.out}")
            except Exception as e:  # sin internet o feed caido: se reintenta en el siguiente ciclo
                print(f"{datetime.now():%Y-%m-%d %H:%M:%S}  error: {e}")
            if a.once:
                break
            try:
                time.sleep(a.interval)
            except KeyboardInterrupt:
                print("detenido")
                break


if __name__ == "__main__":
    main()
