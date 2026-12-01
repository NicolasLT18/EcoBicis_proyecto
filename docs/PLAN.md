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
| 4 | Tasas μ (rentas) y λ (devoluciones) por estación y bloque de 15 min, corrigiendo la censura | Siguiente |
| 5 | Primer resultado: niveles óptimos a las 5:00 vs. inventario real, repetición sin vehículos (Buenavista primero) | Pendiente |
| 6 | Simulador con vehículos (49 × 20, trayectos por hora del día) | Pendiente |
| 7 | Políticas de despacho y experimentos (curvas vs. número de vehículos, reserva, tiempo de trayecto 20/30/45 min) | Pendiente |
| 8 | Reporte en español | Pendiente |

El motor corre para las 676 estaciones; los resultados se presentan primero para Buenavista (271, 266, 273, 548, 268, 547, 264, 176).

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
