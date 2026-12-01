# Problemas encontrados y cómo se resolvieron

Este documento junta los problemas técnicos y de datos que surgieron, qué decisión se tomó en cada caso y qué limitación queda. Sirve para responder preguntas sobre la metodología.

## 1. Datos

### 1.1 Ecobici no publica el inventario de las estaciones
**Problema.** Los datos abiertos solo traen viajes. No dicen cuántas bicis había en cada estación ni cuándo los vehículos de balanceo movieron bicis.
**Solución.** Se reconstruye el inventario siguiendo a cada bici por su ID. Si una bici se ancla en A y su siguiente viaje sale de B ≠ A, la operación la movió (~251 mil movimientos en septiembre y octubre, ~4,100 por día).
**Limitación.** Solo se conoce una *ventana* de tiempo para cada movimiento, no la hora exacta. Se supone que ocurre a la mitad de la ventana (como máximo 2 h después del anclaje o antes de la siguiente renta), y se adelanta si la estación se pasaría de su capacidad. El feed GBFS `station_status` daría el inventario real para validar.

### 1.2 La capacidad de las estaciones no viene en los viajes
**Problema.** El análisis exploratorio trataba la capacidad como desconocida.
**Solución.** Se toma del feed público GBFS de Ecobici (`station_information`), que da los puertos de las 677 estaciones.
**Limitación.** Es una foto del 27 de noviembre de 2026; la capacidad en septiembre y octubre pudo ser un poco distinta.

### 1.3 IDs dobles de estación
Doce estaciones aparecen como `271-272`. Cada una es **una** estación física con los puertos sumados (el GBFS lo confirma: 271 tiene 74). Se usa el primer número.

### 1.4 Días que no son normales
Se excluyen o se tratan aparte: el feriado del 16 de septiembre, el cierre de Buenavista del 14 al 16 de septiembre y los cierres rotativos de octubre (grupos de 10 a 34 estaciones apagadas 1–2 días). Las estaciones con 2 eventos o menos en un día se consideran cerradas ese día.

### 1.5 Pocos datos
Solo hay septiembre y octubre de 2026: se entrena con septiembre y se prueba con los 22 días hábiles útiles de octubre. Los experimentos con vehículos usan los primeros 10 de esos días.

## 2. Reconstrucción del inventario

### 2.1 Estación 271 por encima de su capacidad
**Problema.** La primera reconstrucción dejaba a 271 con más bicis que puertos en ~21 % de los bloques de 15 min (hasta 55 % entre 18 y 20 h). No hay corral en Buenavista (confirmado por el equipo), así que era un error.
**Causas encontradas y corregidas:**
1. Las bicis cuyo último viaje termina semanas antes del fin del periodo (taller, bodega) se quedaban "estacionadas" para siempre en esa estación. Ahora se retiran 2 h después de su último anclaje.
2. El inventario inicial del 1 de septiembre no respetaba la capacidad. Ahora está topado.
3. Las rentas del 31 de agosto (que vienen en el archivo de septiembre) se contaban al aplicar el tope de capacidad, pero no en el inventario final. Eso dejaba un exceso constante de +1 bici.

**Resultado.** Solo el 0.02 % de los bloques de todo el sistema queda por encima de la capacidad (2 % en 271, siempre por 1 bici).

### 2.2 Bicis "en el camión" a las 5:00
**Problema.** Los movimientos nocturnos se ubican a la mitad de su ventana, así que a las 5:00 muchas bicis aparecen como "en tránsito". El conteo de bicis ancladas al amanecer da 4,547, aunque hay unas 6,600 en la flota.
**Solución.** En el simulador con vehículos, esas bicis se cuentan en su estación de destino a las 5:00 (~6,250 bicis), porque el turno de noche ya las entregó. En la comparación de posicionamiento nocturno (paso 5) se dejó el conteo original. Esa comparación es justa porque todas las políticas usan el mismo número de bicis, pero el nivel absoluto de viajes perdidos está sobreestimado.

## 3. Demanda

### 3.1 Demanda censurada
**Problema.** Cuando una estación está vacía, las rentas que no ocurrieron no aparecen en los datos (y lo mismo pasa con las devoluciones cuando está llena). Promediar lo observado subestima la demanda justo donde más importa.
**Solución.** Las tasas se estiman dividiendo los eventos entre el tiempo en que la estación *podía* atender (tenía bicis o lugares). Es el estimador de máxima verosimilitud de un proceso de Poisson observado solo en ese tiempo.

### 3.2 La primera corrección infló la demanda de 271
**Problema.** Con la primera versión, las devoluciones estimadas en 271 a las 18 h salían de 380–420 por hora, contra 119 observadas. La reconstrucción marcaba la estación "llena" en tramos donde, en realidad, alguien sí devolvió una bici: el retiro de la operación había ocurrido antes de lo estimado.
**Solución.** Un tramo "vacío" que termina con una renta, o "lleno" que termina con una devolución, contradice los datos y no cuenta como tiempo censurado. Ahora 271 da ~140 por hora (contra 119 observadas), que es razonable.

### 3.3 Viajes perdidos de la operación actual
No se registran. Se estiman como tasa de rentas × minutos vacía + tasa de devoluciones × minutos llena, a partir de la reconstrucción. Depende de la calidad de esa reconstrucción (punto 1.1).

## 4. Modelo UDF (Raviv & Kolka, 2013)

### 4.1 La aproximación del artículo rompe la convexidad
**Problema.** El artículo aproxima la integral con la probabilidad a la mitad de cada paso. Con pasos de 5 min, eso hacía que la UDF dejara de ser convexa cerca de 0 bicis, y un test lo detectó.
**Solución.** La integral de cada paso se calcula de forma exacta, con la exponencial de una matriz aumentada (Van Loan, 1978). La UDF es exacta para tasas constantes por bloque y ya no depende del tamaño del paso.

### 4.2 Las "cotas" del artículo no siempre acotan
Un revisor automático encontró un caso (capacidad 5, tasas altas) en el que la cota superior del artículo queda por debajo del valor real: las probabilidades no son monótonas dentro de un paso grande. Se documentó y se agregó una opción para refinar el paso; un test reproduce el caso.

### 4.3 El óptimo pide más bicis de las que existen
**Problema.** Si cada estación amanece en su nivel óptimo, harían falta ~10,900 bicis ancladas, más que toda la flota.
**Solución.** Se reparte un número fijo de bicis. Como la UDF es convexa, basta con asignar las bicis una por una donde más viajes salvan, y eso da el reparto óptimo.

## 5. Datos de operación que no teníamos

| Dato | Valor usado | Fuente |
|---|---|---|
| Vehículos de balanceo | 49 | Supuesto (no se conoce la flota real) |
| Bicis por vehículo | 20 | Supuesto (no se conoce la flota real) |
| Trayecto en hora pico | 30–45 min | Reporte de un conductor |
| Carga y descarga | 30 s por bici | **Supuesto** |
| Velocidad | 8 km/h en pico, 16 km/h fuera de pico, + 10 min fijos por trayecto; distancia en línea recta × 1.3 | **Supuesto** calibrado al punto anterior |

Por eso se corren escenarios conservador y pesimista (menos vehículos, cargas más chicas, tráfico más lento) y un barrido del tiempo de trayecto.

## 6. Simplificaciones del simulador

- Un usuario que encuentra la estación vacía pierde el viaje; no camina a otra estación.
- Una devolución en estación llena se desvía a la estación más cercana con lugar y cuenta como devolución perdida.
- La demanda no observada solo se agrega para rentas. Su destino y duración se toman al azar de los viajes reales de esa estación ese día.
- La alarma del despacho UDF usa la misma cadena de Markov (probabilidad de vaciarse o llenarse en 2 h). El modelo predictivo del equipo puede conectarse en su lugar.
- La UDF valora cada movimiento hasta el fin del día de operación (1:00).
- Un solo depósito de reserva, junto a Buenavista.
- Los vehículos empiezan el día repartidos por la ciudad (centros de k-medias de las estaciones, con más vehículos donde hay más demanda). En el despacho por zonas, cada uno empieza dentro de su zona.
- La alarma (qué estaciones están en riesgo) se recalcula cada 30 min, que es el periodo de decisión acordado. Un vehículo que se libera entre dos recálculos usa la última lista de alarmas, con los inventarios del momento.

## 7. Problemas del simulador y de cómputo

### 7.1 Un vehículo se quedaba atorado en una estación llena
**Problema.** La corrida con 70 vehículos no terminaba. Un vehículo traía 3 bicis sobrantes y estaba en una estación llena. La política veía lugar en esa estación porque contaba una recolección ya planeada que todavía no ocurría. Lo mandaba a descargar ahí, el trayecto duraba 0 min, no cabía ninguna bici, el vehículo quedaba libre y se repetía lo mismo sin que avanzara el reloj.
**Solución.** (1) La política solo cuenta los lugares que ya están libres, no los que una recolección planeada va a liberar (y lo mismo para las bicis disponibles). (2) Si un vehículo no logra descargar nada, espera a la siguiente ronda de decisiones (máximo 30 min) en vez de decidir otra vez en ese mismo instante. Un test reproduce el caso.

### 7.2 Memoria
**Problema.** El despacho UDF guarda las distribuciones de probabilidad que ya calculó para no repetirlas. Guardaba las de todo el día, y cada proceso llegó a 6 GB. El sistema mató un proceso por falta de memoria y la corrida se quedó esperando para siempre.
**Solución.** Solo se guardan las del paso de tiempo actual: las de pasos anteriores nunca se vuelven a usar. Además, los procesos se reinician cada 20 simulaciones, y si una simulación se pierde, la corrida falla en vez de colgarse.

### 7.3 Riesgo de que los vehículos se amontonen en una zona
**Problema.** Cada vehículo elige el mejor movimiento cerca de donde está, y ninguna regla reparte la flota por zonas. A lo largo del día podrían irse al centro y dejar la periferia sin cobertura.
**Solución (propuesta del equipo).** Una variante del despacho UDF por zonas:
- 8 zonas grandes. Cada una tiene al menos 2 vehículos y el resto se reparte según su necesidad.
- La necesidad es la suma de la UDF de las estaciones de la zona con las bicis que tienen, o sea, los viajes que se perderían sin vehículos.
- Cada viaje de un vehículo debe empezar o terminar en su zona, así que sí puede traer bicis de fuera.
- Con "préstamo", un vehículo sin trabajo en su zona ayuda a la zona de al lado.
- Con "bloques", el reparto se recalcula a las 10, 16 y 21 h con el inventario del momento.

**Resultado.** Las tres variantes bajan ~1,000 viajes perdidos al día frente al despacho UDF inicial (6,520 contra 7,540 con 49 vehículos). Un control sin zona fija por vehículo, pero con la misma lista de alarmas por zona, da 6,305. O sea, el problema real era que la alarma solo veía las 30 estaciones más en riesgo de todo el sistema. Eso dejaba zonas enteras (el Centro, 20 % de la demanda) con pocos vehículos.

### 7.4 La comparación con la operación actual no es directa
**Problema.** No sabemos cuántos viajes pierde hoy Ecobici. La estimación directa (rentas × minutos vacía + devoluciones × minutos llena) da 6,958 al día. Repetir en el simulador los movimientos que reconstruimos da 5,189.
**Por qué difieren.** La repetición favorece a la operación real. Un movimiento solo se detecta porque después alguien rentó esa bici en el destino, y la entrega se ubica como máximo 2 h antes de esa renta. Es decir, los movimientos repetidos "saben" a dónde y cuándo hará falta la bici. La estimación directa depende de en qué momento de su ventana ubicamos cada movimiento.
**Decisión.** Reportar las dos cifras y decir que la propuesta (6,305) queda entre ellas. Para cerrar la comparación hace falta el inventario real (`station_status`) o una prueba piloto.

## 8. Errores encontrados por el revisor automático del PR

| Hallazgo | Estado |
|---|---|
| Las cotas del artículo pueden fallar con pasos grandes (4.2) | Corregido y documentado |
| Fechas como `numpy.datetime64` al elegir los días de prueba | Corregido (se convierten a `Timestamp`) y con test |
| Las bicis en servicio antes de la fecha de inicio desaparecían si el inicio se movía | Corregido: la reconstrucción arranca desde el inicio de los datos; con test |
| Las bicis vistas por primera vez antes del arranque de la reconstrucción (viajes viejos sueltos) no contaban en el inventario inicial | Corregido: se ubican donde estaban ancladas en ese momento; con test |
| El despacho valoraba todas las cargas (5, 10, 15 o 20 bicis) a la hora de llegada de la carga más grande | Corregido: cada carga se valora a su propia hora de llegada; con test |
