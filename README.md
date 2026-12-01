# Ecobici: redistribución con modelos de inventario

Plan acordado: [`docs/PLAN.md`](docs/PLAN.md). **Resultados de la simulación: [`reporte/REPORTE_SIMULACION.md`](reporte/REPORTE_SIMULACION.md).** Problemas encontrados y decisiones: [`docs/PROBLEMAS.md`](docs/PROBLEMAS.md). Reporte técnico previo: [`reporte/REPORTE_TECNICO.md`](reporte/REPORTE_TECNICO.md).

## Estructura

| Ruta | Contenido |
|---|---|
| `config.yaml` | Todos los parámetros (datos, flota, despacho, UDF) |
| `src/ecobicis_proyecto/data.py` | Carga y limpieza de viajes y estaciones (antes `datasetting.py`) |
| `src/ecobicis_proyecto/inventory.py` | Reconstrucción del inventario por estación y movimientos de la operación |
| `src/ecobicis_proyecto/udf.py` | Motor UDF (Raviv & Kolka 2013) |
| `src/ecobicis_proyecto/rates.py` | Tasas de rentas y devoluciones corregidas por censura; interfaz `RateForecaster` |
| `src/ecobicis_proyecto/static.py` | Niveles óptimos a las 5:00 y repetición de días sin vehículos |
| `src/ecobicis_proyecto/sim.py` | Simulador de un día con vehículos de balanceo |
| `src/ecobicis_proyecto/policies.py` | Políticas: sin vehículos, umbral, despacho UDF (con reserva y alarmas / vehículos por zona opcionales) |
| `src/ecobicis_proyecto/experiments.py` | Experimentos de flota y reserva sobre días de octubre |
| `src/ecobicis_proyecto/run_experiment.py` | Reproduce todos los resultados |
| `tests/` | Tests (`uv run pytest`) |
| `datasetting.py` | Compatibilidad: los notebooks siguen usando `from datasetting import ...` |
| `*.ipynb` | Exploración |

## Uso

```bash
uv sync
uv run pytest
uv run python -m ecobicis_proyecto.run_experiment --config config.yaml   # ~45 min con 4 procesos; tablas en outputs/, figuras en reporte/figs/
# --stage static | zones | dispatch | robustness | zonal | spread  para correr una sola parte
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
