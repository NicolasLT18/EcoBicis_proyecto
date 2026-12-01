# Plan de redistribución Ecobici (acordado)

> Este plan resume lo acordado en la discusión sobre el brief del proyecto. Las decisiones marcadas como *supuesto* se pueden ajustar en `config.yaml`.

## Objetivo

Reducir los viajes perdidos, es decir los usuarios que encuentran una estación vacía (no pueden rentar) o llena (no pueden devolver), sobre todo en hora pico. Entregable: un simulador que repite días reales y compara políticas de redistribución.

## Datos de operación conocidos

| Dato | Valor | Fuente |
|---|---|---|
| Vehículos de balanceo | 49 en todo el sistema | Información recabada por el equipo |
| Capacidad por vehículo | 20 bicis | Información recabada por el equipo |
| Trayecto en hora pico | 30–45 min (solo el trayecto, sin cargar ni descargar) | Reporte de un conductor |
| Carga y descarga | ~30 s por bici | *Supuesto* |
| Bicis movidas por la operación | ~4,100 al día | Reconstrucción con IDs de bici |

Chequeo de consistencia: 4,100 bicis ÷ 49 vehículos ≈ 84 bicis por vehículo al día, unas 4 cargas completas.

## La propuesta

1. **De noche: posicionamiento estático.** Cada estación amanece (5:00) en el nivel que minimiza su UDF del día (Raviv & Kolka 2013).
2. **De día: despacho cada 30 min** y cada vez que un vehículo queda libre.
   - **Alarma:** el modelo predictivo del equipo (riesgo de llenarse o vaciarse en 2 h) selecciona las estaciones candidatas.
   - **Prioridad:** la UDF decide qué par origen → destino atiende cada vehículo y cuántas bicis mueve (k = 1..20). El beneficio se evalúa a la **hora real de llegada**, considerando el tráfico.
   - Se elige lo que más viajes salva por minuto de trabajo, y solo se compromete el siguiente trabajo de cada vehículo.
3. **Opcional: reserva** cerca de los puntos críticos (por ejemplo Buenavista), para acortar trayectos en hora pico.

Con trayectos de 30–45 min, un movimiento completo en hora pico toma de 1 h 20 min a casi 2 h. Por eso lo que se hace **antes** del pico (de noche y entre 15:30 y 16:30) pesa más que el despacho durante el pico.

## Políticas a comparar

1. Sin vehículos.
2. Operación actual (movimientos inferidos de los datos, repetidos tal cual).
3. Regla de umbral (< 20 % o > 80 %, la más cercana primero).
4. Despacho UDF.
5. Despacho UDF + reserva.
6. Posicionamiento nocturno, combinable con las anteriores.

## Fases y estado

| Paso | Contenido | Estado |
|---|---|---|
| 1 | Reorganizar el repo: `src/`, `config.yaml`, tests | Hecho |
| 2 | Reconstrucción de inventario para todo el sistema en bloques de 15 min | Hecho (`inventory.py`) |
| 3 | Motor UDF con tests (convexidad, cotas, Monte Carlo, casos límite) | Hecho (`udf.py`) |
| 4 | Tasas μ (rentas) y λ (devoluciones) por estación y bloque de 15 min, corrigiendo la censura | Hecho (`rates.py`) |
| 5 | Primer resultado: niveles óptimos a las 5:00 vs. inventario real, repetición sin vehículos (Buenavista primero) | Hecho (`static.py`, ver abajo) |
| 6 | Simulador con vehículos (49 × 20, trayectos por hora del día) | Hecho (`sim.py`) |
| 7 | Políticas de despacho y experimentos: flota, reserva, escenarios de operación, tráfico, despacho por zonas, operación real repetida | Hecho (`policies.py`, `experiments.py`, `clusters.py`) |
| 8 | Reporte en español | Hecho: `reporte/REPORTE_SIMULACION.md` |

El motor corre para las 676 estaciones; los resultados se presentan primero para Buenavista (271, 266, 273, 548, 268, 547, 264, 176).

## Resultados del paso 5: posicionamiento nocturno

`uv run python -m ecobicis_proyecto.run_experiment --config config.yaml` (~5 min). Se entrena con septiembre y se prueba con los 22 días hábiles de octubre. Cada estación repite su día **sin vehículos durante el día**, con la demanda real más la demanda que no se vio cuando la estación estaba vacía o llena (~5,400 intentos por día en todo el sistema).

| Nivel a las 5:00 | Bicis en estaciones | Viajes perdidos por día (sistema) | Buenavista |
|---|---|---|---|
| Real (reconstruido) | 4,547 | 10,868 | 1,459 |
| UDF con las **mismas** bicis | 4,547 | 10,594 (−2.5 %) | 1,459 (igual) |
| Todas a media capacidad | 8,527 | 10,604 | 1,582 |
| UDF sin límite de bicis | 10,870 | 7,653 (−30 %) | 1,402 |

Qué dice esto:

1. **Repartir mejor las mismas bicis de noche ayuda poco** (−2.5 % en el sistema, nada en Buenavista). La operación actual ya deja las estaciones razonablemente bien a las 5:00.
2. **Faltan bicis ancladas al amanecer.** El óptimo sin límite pide ~10,900 bicis en estaciones a las 5:00, más que toda la flota (~6,600). Con más bicis disponibles al amanecer se evitarían hasta ~3,200 viajes perdidos al día.
3. **Buenavista no se arregla de noche.** Aun en su mejor nivel, 271 pierde ~740 devoluciones en la tarde (`reporte/figs/06_udf_estaciones.png`). Ahí solo ayudan los vehículos durante el día o una reserva. Es justo lo que medirá el simulador.
4. **La corrección por censura importa donde más duele:** 271 recibe ~140 devoluciones por hora a las 18 h contra 119 observadas, y 268 tiene ~24 rentas a las 8 h contra 12.5 observadas (`reporte/figs/05_tasas_censura.png`).

Advertencia: las bicis que la operación mueve de noche quedan "en el camión" en la reconstrucción (se estima que se entregan 2 h antes de su siguiente renta). Por eso las 4,547 bicis ancladas a las 5:00 probablemente están subestimadas. La comparación entre políticas es justa porque todas usan el mismo número de bicis.

## Resultados con vehículos (pasos 6 y 7)

Ver `reporte/REPORTE_SIMULACION.md`. En corto, con 49 vehículos, viajes perdidos por día: sin vehículos 14,122, regla de umbral 9,313, despacho UDF con alarmas por zona 6,305. La operación actual queda entre 5,189 y 6,958 según cómo se estime, así que todavía no se puede comparar con ella sin el inventario real (`station_status`) o un piloto.

## Riesgos y decisiones abiertas

- **Demanda censurada.** Cuando una estación está vacía no se observan las rentas que no ocurrieron. μ se estima solo con el tiempo en que la estación tenía bicis, y λ solo con el tiempo en que tenía lugares libres. La repetición de días reales agrega esa demanda no observada.
- **Capacidad como límite duro.** No hay corral: una estación nunca tiene más bicis que puertos. La primera reconstrucción dejaba a 271 por encima de 74 en ~20 % de los bloques. Venía de dos errores que ya están corregidos: (1) las bicis cuyo último viaje termina semanas antes del fin del periodo (taller o bodega) se quedaban "estacionadas" para siempre, y ahora se retiran 2 h después de su último anclaje; (2) el inventario inicial no respetaba la capacidad. Ahora solo el 0.05 % de los bloques de todo el sistema queda por encima, y en 271 el exceso en hora pico es siempre de 1 bici.
- **Hora exacta de los movimientos.** Solo se conoce una ventana. Registrar el feed GBFS `station_status` cada 5–15 min daría el inventario real para validar.
- **Pocos días.** Solo septiembre y octubre: ~41 días hábiles útiles.

## Referencias

- Raviv, T. & Kolka, O. (2013). Optimal inventory management of a bike-sharing station. *IIE Transactions*, 45(10).
- Florian, H. et al. (2024). Decision system based on Markov chains for sizing the rebalancing fleet of bike sharing stations. *Applied Sciences*, 14, 6743.
- Christodoulopoulos, A. et al. (2026). An integrated machine learning framework for bike sharing demand forecasting and dynamic pricing. *Discover Cities*, 3:258.

## Nota técnica sobre la UDF

Raviv & Kolka aproximan la integral con la probabilidad a la mitad de cada paso. Con pasos de 5 min esa aproximación rompe la convexidad cerca de I0 = 0. Aquí la integral de cada paso se calcula de forma exacta (exponencial de una matriz aumentada, Van Loan 1978). Así la UDF es exacta para tasas constantes por bloque, y el paso solo fija la resolución de tiempo para valuar movimientos.
