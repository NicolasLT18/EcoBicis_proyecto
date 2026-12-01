# Ecobici: redistribución con modelos de inventario

Plan acordado: [`docs/PLAN.md`](docs/PLAN.md). Reporte técnico previo: [`reporte/REPORTE_TECNICO.md`](reporte/REPORTE_TECNICO.md).

## Estructura

| Ruta | Contenido |
|---|---|
| `config.yaml` | Todos los parámetros (datos, flota, despacho, UDF) |
| `src/ecobicis_proyecto/data.py` | Carga y limpieza de viajes y estaciones (antes `datasetting.py`) |
| `src/ecobicis_proyecto/inventory.py` | Reconstrucción del inventario por estación y movimientos de la operación |
| `src/ecobicis_proyecto/udf.py` | Motor UDF (Raviv & Kolka 2013) |
| `tests/` | Tests (`uv run pytest`) |
| `datasetting.py` | Compatibilidad: los notebooks siguen usando `from datasetting import ...` |
| `*.ipynb` | Exploración |

## Uso

```bash
uv sync
uv run pytest
```

```python
from ecobicis_proyecto.config import load_config
from ecobicis_proyecto.inventory import reconstruct
from ecobicis_proyecto.udf import StationUDF

cfg = load_config()
inv = reconstruct(cfg)              # ~1 min con septiembre + octubre
slots = inv.slots(15)               # inventario, flujos y minutos vacía/llena por estación y bloque de 15 min

u = StationUDF(capacity=30, returns_per_slot=[...], rentals_per_slot=[...])
u.values                            # UDF(I0) para I0 = 0..C
u.optimal_inventory()
u.injection_gain(i0=10, step=u.step_at(45), k=-20)   # viajes perdidos evitados al sacar 20 bicis en 45 min
```
