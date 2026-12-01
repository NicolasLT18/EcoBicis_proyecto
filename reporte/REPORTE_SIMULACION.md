# Redistribución de Ecobici con la UDF: resultados de la simulación

**Cómo leer las cifras.** "Sin vehículos" es una simulación: la demanda real de octubre sin ningún camión moviendo bicis durante el día. No es la situación actual. Lo que sale de los datos actuales (la operación de hoy de Ecobici, incluidos los movimientos de bicis que hace) se marca como "datos actuales".

**Vehículos.** No se conoce la flota real de Ecobici. Los 49 vehículos de 20 bicis, los tiempos de trayecto y los 30 s por bici son supuestos de la simulación.

**Periodo.** Las tasas se entrenaron con septiembre de 2026. La prueba con vehículos usa los primeros 10 días hábiles de octubre y el posicionamiento nocturno usa los 22 días hábiles útiles. Cifras en viajes perdidos por día (rentas que no se pudieron hacer + devoluciones en estación llena), promedio de los días de prueba.

**Cómo se reproduce.** `uv run python -m ecobicis_proyecto.run_experiment --config config.yaml` (unos 45 min con 4 procesos). Las tablas quedan en `outputs/` y las figuras en `reporte/figs/`. Los problemas encontrados y las decisiones tomadas están en `docs/PROBLEMAS.md`.

## Resumen

| Política (49 vehículos × 20 bicis) | Viajes perdidos / día | Buenavista |
|---|---:|---:|
| Sin vehículos durante el día (simulación) | 14,122 | 1,882 |
| Regla de umbral (20 % / 80 %) | 9,313 | 1,291 |
| Despacho UDF (versión inicial) | 7,540 | 546 |
| Despacho UDF con vehículos por zona | 6,520 | 445 |
| **Despacho UDF con alarmas por zona** | **6,305** | 460 |
| Datos actuales: operación de Ecobici, estimada directo | 6,958 | 227 |
| Datos actuales: movimientos de Ecobici repetidos en el simulador | 5,189 | 142 |

1. **El despacho UDF le gana claramente a la regla de umbral:** 32 % menos viajes perdidos con la misma flota (−3,000 al día) y 55 % menos que la simulación sin vehículos. La ventaja se mantiene en los escenarios conservador y pesimista y con tráfico más lento.
2. **Con 20 vehículos, el despacho UDF por zonas (7,623) pierde menos viajes que la regla de umbral con 49 (9,313).** Después de ~35 vehículos, cada vehículo extra salva poco: el límite pasa a ser el número de bicis, no los vehículos.
3. **La reserva junto a Buenavista ayuda a Buenavista** (−20 % a −23 % ahí), pero casi no mueve el total del sistema con 49 vehículos. Con 20 bicis ya se obtiene casi todo el beneficio.
4. **Contra la operación actual no podemos dar una cifra confiable.** Las dos formas de estimarla quedan una arriba y otra abajo de nuestra propuesta (6,958 y 5,189 contra 6,305). Ver la sección 5.

## 1. Cómo funciona la propuesta

- **Una cadena de Markov por estación.** Estados de 0 a C bicis, tasas de renta y devolución por bloque de 15 min, corregidas por censura (lo que no se pudo rentar porque la estación estaba vacía). Con ella se calcula la UDF: los viajes que se esperan perder en el resto del día según con cuántas bicis está la estación ahora.
- **Alarma, cada 30 min y cada vez que se libera un vehículo.** Para cada estación se calcula la probabilidad de vaciarse o llenarse en las próximas 2 h. Si pasa de 40 %, la estación es candidata. Aquí se conectaría el modelo predictivo del equipo.
- **Decisión.** Entre las candidatas, cada vehículo elige de dónde sacar bicis, a dónde llevarlas y cuántas (5, 10, 15 o 20). Se queda con lo que más viajes salva por minuto de trabajo, evaluado a la hora en que llegaría (con tráfico de hora pico).
- **Alarmas por zona (mejora de esta versión).** La ciudad se divide en 8 zonas y la lista de candidatas incluye las estaciones más en riesgo de *cada* zona, no solo las 30 más en riesgo del sistema.

## 2. ¿Cuántos vehículos conviene tener?

![Viajes perdidos según la flota](figs/08_despacho_vehiculos.png)

| Vehículos | Umbral | UDF inicial | UDF por zonas (fijas) |
|---:|---:|---:|---:|
| 10 | 12,666 | 10,036 | (no aplica: menos de 2 por zona) |
| 20 | 11,075 | 8,691 | 7,623 |
| 35 | 9,763 | 7,865 | 6,820 |
| 49 | 9,313 | 7,540 | 6,520 |
| 70 | 9,096 | 7,283 | 6,308 |

- De 35 a 49 vehículos se salvan unos 300 viajes al día (≈ 21 por vehículo extra). De 49 a 70, unos 210 (≈ 10 por vehículo).
- Aun con 70 vehículos se pierden unas 5,800 rentas al día. A las 5:00 hay unas 6,250 bicis en estaciones, y en hora pico no alcanzan: más vehículos no crean bicis. Para bajar de ahí habría que poner más bicis en circulación o reducir las que pasan el día fuera de servicio.

**Escenarios de operación** (figura 10):

| Escenario | Umbral | UDF inicial | UDF por zonas |
|---|---:|---:|---:|
| Base: 49 vehículos × 20 bicis | 9,313 | 7,540 | 6,520 |
| Conservador: 39 × 16, tráfico × 1.25 | 10,222 | 8,329 | 7,262 (reparto por bloques) |
| Pesimista: 29 × 15, tráfico × 1.25, 45 s por bici | 10,948 | 9,085 | — |

![Escenarios de operación y tráfico](figs/10_escenarios_operacion.png)

Con tráfico 50 % más lento (trayecto promedio de 47 min), el despacho UDF inicial pierde 8,465 al día, todavía menos que la regla de umbral con tráfico normal (9,313).

## 3. ¿Conviene repartir los vehículos por zonas?

Se probó la propuesta del equipo: 8 zonas, al menos 2 vehículos por zona y el resto según la UDF de la zona (los viajes que se perderían ahí sin vehículos). Cada viaje del vehículo debe empezar o terminar en su zona. Hubo tres variantes: zonas fijas desde las 5:00, con préstamo a la zona vecina, y con reparto recalculado a las 10, 16 y 21 h.

![Despacho por zonas](figs/13_despacho_por_zonas.png)

- **Las tres variantes dan casi lo mismo y bajan ~1,000 viajes perdidos al día** frente al despacho UDF inicial (6,520 contra 7,540 con 49 vehículos).
- **La mejora no viene de amarrar los vehículos a una zona, sino de mirar todas las zonas.** El despacho inicial solo veía las 30 estaciones más en riesgo de todo el sistema, y dejaba al Centro (20 % de la demanda) con 6 vehículos en promedio. Como control, se corrió el despacho sin zona fija por vehículo pero con la lista de alarmas por zona, y dio 6,305: 215 viajes menos que con zonas fijas.
- **Recomendación:** usar la lista de alarmas por zona. Asignar cada vehículo a una zona es razonable si facilita la operación, con un costo de ~3 %.

![Vehículos por zona a lo largo del día](figs/12_vehiculos_por_zona.png)

## 4. ¿Ayuda una reserva? ¿Dónde y de qué tamaño?

**Dónde.** Para cada zona se comparan los viajes que se pierden aun con cada estación en su nivel ideal a las 5:00 con los que se perderían si las bicis se pudieran mover libremente dentro de la zona. Lo que queda en el segundo caso no se arregla con camiones dentro de la zona: hace falta traer o sacar bicis de fuera.

![Diagnóstico por zonas](figs/11_diagnostico_zonas.png)

- **Buenavista es el caso claro.** El 71 % de sus viajes perdidos no se arregla moviendo bicis dentro de la zona (1,011 de 1,431 al día). La zona recibe ~550 bicis más de las que salen cada día. Es el único lugar donde una reserva tiene sentido de entrada.
- Otras dos zonas tienen una parte menor que no se arregla dentro (Juan Vázquez de Mella y Esopo, ~120–140 viajes al día). En el resto de las zonas casi todo se resuelve moviendo bicis entre sus propias estaciones.

**Tamaño** (despacho UDF inicial con 49 vehículos, reserva junto a Buenavista):

| Bicis en la reserva | Sistema | Buenavista |
|---:|---:|---:|
| 0 | 7,540 | 546 |
| 20 | 7,463 | 418 |
| 40 | 7,422 | 438 |
| 80 | 7,312 | 421 |

![Reserva](figs/09_reserva_buenavista.png)

- Con 20 bicis se obtiene casi todo el beneficio en Buenavista (−23 %). Más bicis apenas cambian el resultado ahí.
- La reserva vale más cuando hay pocos vehículos: con 10 vehículos baja el total de 10,036 a 9,106 (−930 al día).
- La reserva no se probó junto con las alarmas por zona. Es lo siguiente que correríamos.

## 5. Comparación con la operación actual de Ecobici

Los datos traen los viajes, no los movimientos de bicis que hace la operación, y hay dos formas de estimar cuántos viajes pierde hoy la operación:

1. **Directo de los datos: 6,958 al día.** Es la tasa de rentas × los minutos que la estación estuvo vacía según la reconstrucción, más las devoluciones × los minutos llena. Depende de dónde ubicamos cada movimiento dentro de su ventana de tiempo (`docs/PROBLEMAS.md`, 1.1).
2. **Repitiendo sus movimientos en el simulador: 5,189 al día.** Esta cifra favorece a la operación real. Un movimiento solo se detecta porque, después, alguien rentó esa bici en la estación de destino. Además, la entrega se ubica a lo más 2 h antes de esa renta. O sea, la repetición "sabe" a dónde y cuándo iban a hacer falta las bicis.

Nuestra propuesta (6,305) queda entre las dos. **Con estos datos no se puede afirmar que mejore la operación actual, ni que sea peor.** Sí se puede afirmar que le gana con claridad a una regla de umbral, que es la forma usual de operar sin modelo. Para cerrar la comparación hace falta una de dos cosas:
- **El inventario real de las estaciones:** guardar el feed GBFS `station_status` cada pocos minutos durante unas semanas.
- **Una prueba piloto:** la política en una zona (por ejemplo, Buenavista y alrededores) contra el resto de la ciudad.

## 6. Posicionamiento nocturno

Acomodar las bicis de noche según la UDF, con las mismas bicis que hay hoy, apenas cambia el resultado. En la simulación sin vehículos de día, se pierden 10,594 viajes con el acomodo UDF contra 10,868 con el acomodo de los datos actuales. Con 49 vehículos de día, el acomodo UDF baja de 7,540 a 7,318. El problema de la mañana es cuántas bicis hay ancladas a las 5:00, no dónde están. Buenavista no se arregla de noche: la estación 271 pierde ~740 viajes al día aun en su nivel ideal, porque recibe muchas más bicis de las que salen.

## 7. Limitaciones principales

- **Usuarios.** Si una estación está vacía, el usuario pierde el viaje y no camina a otra estación. Si está llena, se desvía a la más cercana con lugar y cuenta como devolución perdida.
- **Trayectos.** Línea recta × 1.3, 8 km/h en hora pico y 16 km/h fuera de pico, más 10 min fijos. El trayecto promedio del despacho UDF queda en ~30–33 min. Para cubrir otras condiciones se corrió la sensibilidad al tráfico (× 0.75 a × 1.5).
- **Pocos datos.** Dos meses de datos y 10 días de prueba. Las bandas de la figura 08 son intervalos de confianza de 95 % entre días.
- **Alarma.** Usa la misma cadena de Markov. El modelo predictivo del equipo puede ocupar ese lugar sin cambiar lo demás.
